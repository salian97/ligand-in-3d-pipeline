"""
Alignments from a local MMseqs2 search. The one that scales.

Opt-in, and only worth it at scale: one alignment per case. The ColabFold
server is the right answer below roughly ten thousand distinct sequences and
this is the right answer above it, because 400,000 requests at a free shared
service is abusive long before it is slow.

## It shells out to `colabfold_search`, and does not reimplement it

ColabFold's search is not one `mmseqs search` call. It is a multi-step
pipeline -- search UniRef30, expand the alignment, search the environmental
database, filter, convert -- whose details decide alignment quality. Writing
our own would mean quietly diverging from the thing every published Boltz-2
and AlphaFold2 number was produced with, and discovering it only as slightly
worse structures.

So this is an **optional venv extra**, like HADDOCK3 and AlphaFold2: the
tool stays the authority on its own method and the pipeline stays the
orchestrator. Nothing third-party is copied in.

## The databases are already on CVMFS

`/cvmfs/bio.data.computecanada.ca/content/databases/Core/colabfold_dbs/`,
about 578 GB, already in MMseqs2 format, versioned (`2026_03_25` at the time
of writing) and built by Alliance staff *for Boltz-2* -- the EasyBuild recipe
names it. So there is nothing to download. Elsewhere there will be, which is
why `LN3DP_MSA_DATABASES` is a path and `availability()` reports it missing
rather than assuming.

## This cannot run on a login node

A 578 GB index search wants many cores and a lot of memory, which the
Alliance explicitly asks people to keep off login nodes -- where ColabFold
precompute currently runs, because it needs internet and almost no CPU.
Selecting this provider therefore moves the MSA stage into its own Slurm job
that Stage B depends on. The provider itself does not submit anything; it
assumes it is already somewhere it is allowed to work.
"""

import shutil
from pathlib import Path
from typing import Callable, Iterable, List, Mapping, Optional

from ln3d_pipeline.connectors.base import (
    Availability,
    has_module_system,
    run_in_venv,
    venv_python,
)
from ln3d_pipeline.msa.base import FORMAT_A3M, MsaProvider, MsaResult, path_for

#: What `colabfold_search` expects to find in the database directory. Named
#: here so a missing or renamed database is one clear message rather than an
#: mmseqs error about a path nobody recognises.
REQUIRED_DATABASES = (
    "uniref30_2302_db",
    "colabfold_envdb_202108_db",
)


class MMseqs2Provider(MsaProvider):
    name = "mmseqs2"
    output_format = FORMAT_A3M
    #: a3m carries no taxonomy, and `parse_a3m` is called with
    #: `taxonomy=None`, so chains of a complex cannot be paired from it.
    #: Fine for single chains, which is the use case this exists for.
    pairs_chains = False
    needs_internet = False
    needs_databases = True
    #: A 578 GB index search wants many cores and a lot of memory, which is
    #: exactly what the Alliance asks people to keep off a login node. So
    #: selecting this provider moves the MSA stage into its own Slurm job
    #: that Stage B is held behind -- see bin/submit_pipeline.sh.
    needs_compute_node = True

    def __init__(self, venv=None, databases=None):
        from ln3d_pipeline.config import cluster_settings

        self.venv = Path(venv or cluster_settings.MSA_MMSEQS2_VENV).expanduser()
        self.databases = Path(
            databases or cluster_settings.MSA_DATABASES
        ).expanduser()

    # -- availability ------------------------------------------------------

    def missing_requirements(self) -> List[str]:
        missing = []
        if venv_python(self.venv) is None:
            missing.append(f"no virtualenv at {self.venv}")
        elif not (self.venv / "bin" / "colabfold_search").is_file():
            missing.append(f"virtualenv at {self.venv} has no colabfold_search")
        if shutil.which("mmseqs") is None:
            missing.append("mmseqs is not on PATH"
                           + (" (module load mmseqs2)" if has_module_system() else ""))
        if not self.databases.is_dir():
            missing.append(f"no sequence databases at {self.databases}")
        else:
            absent = [
                name for name in REQUIRED_DATABASES
                if not (self.databases / name).exists()
            ]
            if absent:
                missing.append(
                    f"{self.databases} is missing {', '.join(absent)}"
                )
        return missing

    def availability(self) -> Availability:
        missing = self.missing_requirements()
        return Availability(
            name=self.name,
            installed=not missing,
            detail=(
                "local MMseqs2 search; needs a compute node and ~578 GB of "
                "databases. Worth selecting above roughly ten thousand "
                "distinct sequences, where the ColabFold server stops being "
                "appropriate."
                + (f" Missing: {'; '.join(missing)}" if missing else "")
            ),
            remedy=(
                ("module load mmseqs2\n"
                 f"    virtualenv --no-download {self.venv}\n"
                 f"    {self.venv}/bin/pip install colabfold\n"
                 "    colabfold is not in the Alliance wheelhouse, so this needs a\n"
                 "    LOGIN node for PyPI access."
                 if has_module_system() else
                 "mmseqs on PATH: a static build from\n"
                 "    https://github.com/soedinglab/MMseqs2/releases, or your package manager\n"
                 f"    python3 -m venv {self.venv}\n"
                 f"    {self.venv}/bin/pip install colabfold\n"
                 "   ")
                + " Keep it OUT of the project venv:\n"
                "    it pins jax, which cannot share an interpreter with Boltz's torch.\n"
                "    On an Alliance cluster the databases are already at\n"
                "    /cvmfs/bio.data.computecanada.ca/content/databases/Core/colabfold_dbs/<version>;\n"
                "    elsewhere, fetch them from https://colabfold.mmseqs.com/ and point\n"
                "    LN3DP_MSA_DATABASES at them. LN3DP_MSA_MMSEQS2_VENV overrides the venv."
            ),
        )

    # -- searching ---------------------------------------------------------

    def compute(
        self,
        sequences: Mapping[str, str],
        out_dir,
        existing: Optional[Iterable[str]] = None,
        workers: int = 1,
        on_complete: Optional[Callable[[str, Path], None]] = None,
    ) -> MsaResult:
        """One `colabfold_search` over every outstanding sequence at once.

        Batched deliberately: the search loads a 578 GB index before it
        looks at anything, so paying that per sequence would make this
        slower than the web service it replaces. That is the whole reason
        `MsaProvider.compute` takes a mapping rather than one sequence.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        done = set(existing or ())
        outstanding = {
            key: seq for key, seq in sequences.items()
            if key not in done and not path_for(out_dir, key, self.output_format).is_file()
        }
        result = MsaResult()
        if not outstanding:
            return result

        missing = self.missing_requirements()
        if missing:
            for key in outstanding:
                result.failed[key] = f"mmseqs2 provider unavailable: {'; '.join(missing)}"
            return result

        work = out_dir / "_search"
        work.mkdir(parents=True, exist_ok=True)
        query = work / "query.fasta"
        # colabfold_search names its output after the FASTA record, so the
        # record id is the msa_key and the result lands as <msa_key>.a3m.
        query.write_text(
            "".join(f">{key}\n{seq}\n" for key, seq in outstanding.items())
        )

        finished = run_in_venv(
            self.venv,
            ["colabfold_search", str(query), str(self.databases), str(work)],
        )
        if finished.returncode != 0:
            detail = (finished.stderr or finished.stdout or "").strip()[-400:]
            for key in outstanding:
                result.failed[key] = f"colabfold_search failed: {detail}"
            shutil.rmtree(work, ignore_errors=True)
            return result

        for key in outstanding:
            produced = work / f"{key}.a3m"
            if not produced.is_file():
                # One sequence with no hits is that sequence's failure, not
                # the batch's: the other few thousand are still good.
                result.failed[key] = "colabfold_search produced no alignment"
                continue
            target = path_for(out_dir, key, self.output_format)
            shutil.move(str(produced), str(target))
            result.produced[key] = target
            if on_complete is not None:
                try:
                    on_complete(key, target)
                except Exception as exc:  # noqa: BLE001
                    del result.produced[key]
                    result.failed[key] = f"could not store MSA: {exc}"

        shutil.rmtree(work, ignore_errors=True)
        return result
