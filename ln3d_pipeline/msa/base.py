"""
Where a multiple sequence alignment comes from.

A third kind of connector, alongside `Predictor` and `Validator`. MSA
generation is not a backend that turns inputs into structures, nor a check
run over finished ones -- it is a *stage with a pluggable source*, and the
pipeline already treats it that way: `precompute_msas` runs once, keyed by
sequence hash, and everything downstream reads files from a cache.

So a provider's whole job is: given sequences, leave an alignment file per
sequence somewhere, and say what it is called.

## Why the interface takes a batch

Not one sequence at a time. `colabfold_search` loads a 578 GB index before
it searches anything, and paying that per sequence would make a local search
slower than the web service it exists to replace. The ColabFold provider
ignores the batching and loops, which costs nothing because its per-request
overhead is the network.

## Both outputs are first-class

Boltz reads `.a3m` and `.csv` alike (`boltz/main.py`), so a provider returns
*paths* rather than a fixed format and the cache carries whichever arrived.

That is not a cosmetic difference. In the `.csv` form -- what the ColabFold
API returns -- the `key` column carries a **taxonomy id**, and `parse_csv`
uses it to build the mapping that drives **multimer pairing**. `parse_a3m`
is called with `taxonomy=None`. So an a3m alignment is equivalent for a
single chain and *not* equivalent for a protein-protein complex, where
pairing is the point. A provider that can only emit a3m must say so, which
is what `pairs_chains` is for.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Mapping, Optional

from ln3d_pipeline.connectors.base import Availability

#: What a provider writes. Both are accepted by Boltz; see the module
#: docstring for why they are not interchangeable.
FORMAT_CSV = "csv"
FORMAT_A3M = "a3m"


class MsaError(RuntimeError):
    """A provider could not produce an alignment."""


@dataclass
class MsaResult:
    """One stage's worth of work: what was produced, and what was not.

    Failures are returned rather than raised because a precompute pass over
    thousands of sequences must report the ones that failed and keep the
    ones that did not -- the same posture `precompute_msas` already takes
    with its failure log.
    """

    produced: Dict[str, Path] = field(default_factory=dict)
    failed: Dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.produced)


class MsaProvider:
    """Base for anything that can produce alignments."""

    #: Registry key, and what `LN3DP_MSA_PROVIDER` is matched against.
    name: str = ""

    #: What this provider writes, one of FORMAT_CSV or FORMAT_A3M.
    output_format: str = FORMAT_CSV

    #: Whether its output carries the taxonomy needed to pair chains of a
    #: multi-protein complex. False does not mean "unusable" -- it means
    #: "fine for a single chain, degraded for a complex", and the caller
    #: has to decide rather than find out from the structures.
    pairs_chains: bool = True

    #: Whether it needs the internet (and so must run on a login node), or
    #: local databases (and so must not run on one).
    needs_internet: bool = False
    needs_databases: bool = False

    #: Whether the stage must be submitted as its own Slurm job rather than
    #: run inline on the login node, where `bin/submit_pipeline.sh` has
    #: always run it. Declared rather than derived from `needs_databases`:
    #: they coincide today, but one is about what a provider needs and this
    #: is about where it is allowed to work, and the Alliance's rule is
    #: about the second. A provider that got its sequences from somewhere
    #: cheap but still burned sixteen cores would set this too.
    needs_compute_node: bool = False

    def availability(self) -> Availability:
        raise NotImplementedError

    def compute(
        self,
        sequences: Mapping[str, str],
        out_dir,
        existing: Optional[Iterable[str]] = None,
        workers: int = 1,
        on_complete: Optional[Callable[[str, Path], None]] = None,
    ) -> MsaResult:
        """Produce an alignment for each `{msa_key: sequence}`.

        `existing` names keys already in the cache, so a provider can skip
        them without the caller having to filter first -- which matters for
        the local search, where the set of sequences decides how the search
        is batched.

        `workers` is a hint a provider may ignore. **Each provider owns its
        own parallelism**, because the right shape differs: ColabFold is
        network-bound and wants several requests in flight, while a local
        search loads a 578 GB index once and wants a single batched call.
        A stage that imposed one threading model would be wrong for one of
        them.

        `on_complete(key, path)` fires as each alignment lands, **on the
        calling thread**. It exists so the caller can move the file into a
        container and delete the loose copy *as the run proceeds* rather
        than afterwards -- which is what keeps the number of loose files
        proportional to concurrency instead of to the dataset. Returning
        everything and packing at the end would undo that.
        """
        raise NotImplementedError


def path_for(out_dir, msa_key: str, output_format: str) -> Path:
    """Where one sequence's alignment goes."""
    return Path(out_dir) / f"{msa_key}.{output_format}"
