"""
Alignments from the ColabFold MSA server. The default, and the portable one.

This is what the pipeline has always done, moved behind the provider
interface without changing a byte of its behaviour: `boltz.main.compute_msa`
posts to `api.colabfold.com` and writes `<msa_key>.csv`. Despite living in
`boltz/data/msa/mmseqs2.py`, `run_mmseqs2` is an HTTP client -- Boltz ships
no local search at all.

**Why this stays the default.** It needs nothing installed and no databases,
so Ln3DP works on a laptop and on any cluster. For a dataset of a few
thousand distinct sequences it is also simply the right tool: the historical
DrugBank run needed 2,790 alignments for 18,932 pairs, which the sequence
hash already deduplicates down to.

**Where it stops being the right tool** is one alignment per case. A 400,000
sequence run means 400,000 requests at a free shared service, which is
abusive and would be rate-limited long before finishing. That is what
`MMseqs2Provider` is for, and the only reason it exists.
"""

import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

from ln3d_pipeline.connectors.base import Availability
from ln3d_pipeline.msa.base import FORMAT_CSV, MsaProvider, MsaResult, path_for


class ColabFoldProvider(MsaProvider):
    name = "colabfold"
    output_format = FORMAT_CSV
    #: The server returns taxonomy ids in the `key` column, which is what
    #: makes multimer pairing work. The local provider cannot match this
    #: without extra work -- see MMseqs2Provider.
    pairs_chains = True
    needs_internet = True
    needs_databases = False
    #: And so it must stay *on* the login node: compute nodes have no
    #: internet. Network-bound and nearly free of CPU, which is why running
    #: it there has never been a problem.
    needs_compute_node = False

    def __init__(self, server_url: Optional[str] = None, retries: int = 3):
        from ln3d_pipeline.config import cluster_settings

        self.server_url = server_url or cluster_settings.MSA_SERVER_URL
        self.retries = retries

    def availability(self) -> Availability:
        """Always 'installed': the dependency is Boltz, which the pipeline
        already requires, and reachability is a per-request question rather
        than a property of the machine."""
        return Availability(
            name=self.name,
            installed=True,
            detail=(
                f"ColabFold MSA server at {self.server_url}; needs internet, "
                f"so on a cluster it runs on a login node. Right for anything up to a few "
                f"thousand distinct sequences."
            ),
            remedy="",
        )

    def _one(self, key: str, sequence: str, out_dir: Path):
        """Fetch one alignment, with the retry the failure log depends on.

        Returns `(path, None)` or `(None, reason)`. Runs in a worker thread,
        so it touches nothing shared.
        """
        from boltz.main import compute_msa  # lazy: --help must work without the venv

        target = path_for(out_dir, key, self.output_format)
        last_error = "unknown error"
        try:
            for attempt in range(self.retries):
                # run_mmseqs2 caches its per-job tmp dirs by target id, so a
                # previous attempt that died after the server-side job expired
                # leaves a stale cache that every retry would reuse -- sometimes
                # a cached 404. Clear it before each try.
                self._clear_scratch(out_dir, key)
                try:
                    compute_msa(
                        data={key: sequence},
                        target_id=key,
                        msa_dir=out_dir,
                        msa_server_url=self.server_url,
                        msa_pairing_strategy="greedy",
                    )
                    if target.is_file():
                        return target, None
                    last_error = "compute_msa returned without writing the expected csv"
                except Exception as exc:  # noqa: BLE001 - retry on anything, keep going
                    last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(5 * (attempt + 1))
            return None, last_error
        finally:
            # Also on the way out, success or failure. compute_msa leaves a
            # <key>_unpaired_tmp_env/ directory of about six files behind and
            # never removes it, and clearing it only *before* a retry meant
            # every sequence that succeeded first time leaked all six for the
            # life of the run.
            #
            # Measured on real runs 2026-12-09: ~6 inodes per unique
            # sequence. At 400,000 sequences that is 2.4 million -- more than
            # twice the whole quota, and it would have silently undone the
            # MSA packing the cache exists for. Phase 20's own check missed
            # it because it packed hand-written files rather than real
            # compute_msa output, and counted only *.csv.
            self._clear_scratch(out_dir, key)

    @staticmethod
    def _clear_scratch(out_dir: Path, key: str) -> None:
        """Remove ColabFold's per-sequence working files for one key."""
        for stale in Path(out_dir).glob(f"{key}_*tmp*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
            else:
                stale.unlink(missing_ok=True)

    def compute(
        self,
        sequences: Mapping[str, str],
        out_dir,
        existing: Optional[Iterable[str]] = None,
        workers: int = 1,
        on_complete: Optional[Callable[[str, Path], None]] = None,
    ) -> MsaResult:
        """Several requests in flight, one per sequence.

        Deliberately not batched: the cost here is the network round trip,
        so grouping would save nothing and would lose the per-sequence retry
        the failure log depends on. Concurrency lives here rather than in
        the calling stage because it is a property of *this* source -- the
        local search wants the opposite shape.

        `on_complete` fires on the calling thread as each result arrives, so
        the caller can pack and unlink without ever holding more than
        `workers` loose files.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        done = set(existing or ())
        result = MsaResult()

        outstanding = {
            key: seq for key, seq in sequences.items()
            if key not in done and not path_for(out_dir, key, self.output_format).is_file()
        }
        if not outstanding:
            return result

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(self._one, key, seq, out_dir): key
                for key, seq in outstanding.items()
            }
            for future in as_completed(futures):
                key = futures[future]
                try:
                    path, reason = future.result()
                except Exception as exc:  # noqa: BLE001
                    path, reason = None, f"CRASHED: {exc}"
                if path is None:
                    result.failed[key] = reason
                    continue
                result.produced[key] = path
                if on_complete is not None:
                    try:
                        on_complete(key, path)
                    except Exception as exc:  # noqa: BLE001
                        # The alignment exists but could not be stored. That
                        # is this sequence's failure, not the pass's.
                        del result.produced[key]
                        result.failed[key] = f"could not store MSA: {exc}"

        return result
