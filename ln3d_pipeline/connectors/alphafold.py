"""
AlphaFold2, behind the Predictor protocol (paper section 2.4).

AlphaFold2 is not here as a fallback for targets the retrieval hierarchy
misses. A 2,790-target survey of the historical DrugBank run resolved 99.0%
of them from PDB, AlphaFold DB and SWISS-MODEL, so a fallback would serve
about 1% of cases and would not be worth a GPU farm.

It is here because **a user may want AlphaFold2 instead of Boltz-2**, which
is an ordinary request: AlphaFold2 is the established, heavily benchmarked
tool for protein structure, and someone comparing the two, or reproducing
earlier AlphaFold2 work, needs to be able to choose it. That makes the
backend a user-facing choice rather than a consequence of the input's ligand
type, which is the one genuinely new thing this connector introduces.

**What it cannot do.** AlphaFold2 and AlphaFold2-multimer model proteins and
nothing else. There is no small-molecule pathway -- no ligand, no binding
affinity. So "use AlphaFold2 instead of Boltz-2" is available for a
protein--protein complex or a protein on its own, and is simply not
available for a small-molecule ligand. The pipeline refuses that combination
up front, in `ln3dp-check`, rather than discovering it inside a farm job.

**Its own virtualenv, and not by preference.** Installed here it resolves to
numpy 2.4.2 and scipy 1.17.1, while Boltz-2 in this environment runs on numpy
1.26.4 and scipy 1.13.1 -- the same major-version conflict that gives HADDOCK3
its own venv. So it is reached as a subprocess through `run_in_venv`, which
scrubs PYTHONPATH and VIRTUAL_ENV so our packages cannot leak back in through
the side door.

**Which AlphaFold2, specifically.** `alphafold_colabfold`, not DeepMind's
`alphafold` -- and that is a finding rather than a preference. Verified on
Nibi 2026-12-08: `pip install --no-index alphafold==2.3.2` fails outright.
The wheel is in the Alliance wheelhouse but **none of its pinned dependencies
are installable on Python 3.11** -- dm-tree 0.1.6 ships only cp37 and cp310
builds, and tensorflow 2.11.0 and scipy 1.7.0 are absent from the wheelhouse
entirely.

`alphafold_colabfold` 2.3.4 is the same network and the same weights with
ColabFold's data pipeline and unpinned dependencies. It is also the variant
built for precomputed MSAs, which is this pipeline's default mode, so the
substitution runs with rather than against the grain. It is worth stating in
the manuscript all the same: "AlphaFold2" and "AlphaFold2 via ColabFold" are
the same model but not the same software, and most of the field runs the
latter.

One compatibility shim is needed and is narrow enough to be safe: biopython
1.80 removed `Bio.Data.SCOPData`, whose single use in AlphaFold2 is one
3-letter-to-1-letter residue dictionary in `mmcif_parsing.py`. The same
mapping lives in `Bio.Data.PDBData`, and no biopython below 1.80 has a
Python 3.11 build, so aliasing it is the only route.

**The MSA decision.** Stock AlphaFold2 builds its own alignments with
jackhmmer and HHblits against UniRef90, MGnify and BFD -- roughly 1-6 CPU
hours per sequence, which is why ColabFold exists. This pipeline already
computes MSAs for Boltz-2 and caches them by sequence hash, so by default
AlphaFold2 is given those instead (`MSA_MODE_REUSE`), and no database is
read at all.

That default is cheap, but the reason to prefer it is scientific: feeding
both backends the *same* alignment isolates the model as the variable, which
is what makes an AlphaFold2-against-Boltz-2 comparison mean anything. The
native pipeline stays available as `MSA_MODE_NATIVE` for anyone who needs
stock AlphaFold2 behaviour, and the mode used is recorded per case so the
two can never be confused in a results table.

Conversion between the two formats is lossless, which had to be checked
rather than assumed: the cache stores ColabFold's a3m as CSV, and a3m
encodes insertions relative to the query as **lowercase letters**. Had that
casing been flattened, the deletion matrix AlphaFold2 derives from it would
have been silently zeroed and every prediction quietly degraded. Measured
against real cached alignments, 1,968 of 16,383 rows in one and 12,117 of
13,076 in another carry lowercase, and it survives the round trip.

**Known limitation, monomer versus multimer.** The CSV's `key` column is
ColabFold's taxonomy pairing key -- the thing that lets a multimer's chains
be aligned against the *same* organism's homologues rather than an arbitrary
mixture. AlphaFold2-multimer does its own pairing, from species parsed out
of UniProt-style a3m headers, and those keys are numeric taxonomy ids rather
than UniProt headers. So this bridge is correct for a single chain, and for
a multimer it currently hands over unpaired alignments. The keys are carried
into the a3m headers rather than dropped so that the pairing can be
reconstructed, but doing so is the farm runner's work and is not done yet.
Until it is, a multimer in reuse mode is weaker than stock AlphaFold2, and
that must be said plainly rather than discovered in a results table.
"""

from pathlib import Path
from typing import Iterable, Tuple

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.antibody import venv_distribution_version
from ln3d_pipeline.connectors.base import (
    Availability,
    ExecutionEnvironment,
    FarmResources,
    Predictor,
    venv_python,
)

#: Give AlphaFold2 the alignments this pipeline already computed. Default.
MSA_MODE_REUSE = "reuse"
#: Let AlphaFold2 run jackhmmer/HHblits against the CVMFS databases.
MSA_MODE_NATIVE = "native"

MSA_MODES = (MSA_MODE_REUSE, MSA_MODE_NATIVE)

#: Gap characters an aligned sequence may carry. The query never does: it is
#: the sequence everything else is aligned *to*.
GAP_CHARACTERS = "-."


class UnsupportedByAlphaFold(Exception):
    """Raised for a case AlphaFold2 cannot model, with the reason."""


def msa_csv_to_a3m(csv_path, a3m_path, query_name: str = "query") -> int:
    """Convert one cached MSA from Boltz's CSV to a3m. Returns rows written.

    Lossless, and deliberately so -- see this module's header. The sequences
    are copied byte for byte, lowercase included, because that casing *is*
    the insertion record AlphaFold2 reads.

    **The query is the first row.** That had to be established by reading
    real cache files rather than assumed: the `key` column is not a row
    index but ColabFold's *taxonomy pairing key*, used to pair sequences
    across chains of a multimer. A monomer alignment carries `-1` on every
    single row, so treating any particular key as the query would have
    failed on exactly the ordinary case.

    AlphaFold2 folds whichever sequence comes first in an a3m, so getting
    this wrong does not raise -- it returns a confident structure of a
    homologue. The first row is therefore checked for gap characters, which
    a query cannot contain, since it is what everything else is aligned to.
    """
    import csv

    query = None
    query_key = ""
    rows = []
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = (row.get("sequence") or "").strip()
            if not sequence:
                continue
            key = (row.get("key") or "").strip()
            if query is None:
                query, query_key = sequence, key
            else:
                rows.append((key, sequence))

    if query is None:
        raise UnsupportedByAlphaFold(f"{csv_path} contains no sequences")

    gaps = [character for character in GAP_CHARACTERS if character in query]
    if gaps:
        raise UnsupportedByAlphaFold(
            f"the first sequence in {csv_path} contains gap characters "
            f"({''.join(gaps)}), so it is an aligned homologue rather than the "
            f"query. AlphaFold2 folds the first sequence of an a3m, so this file "
            f"would produce a structure of the wrong protein."
        )

    check_alignment_widths([("", query)] + rows, str(csv_path))

    Path(a3m_path).parent.mkdir(parents=True, exist_ok=True)
    with open(a3m_path, "w") as handle:
        # The pairing key is carried into the header rather than dropped.
        # AlphaFold2's monomer pipeline ignores headers, but discarding the
        # keys here would make this conversion one-way, and multimer pairing
        # is the open question this bridge still has to answer.
        handle.write(f">{query_name} key={query_key}\n{query}\n")
        for index, (key, sequence) in enumerate(rows, start=1):
            handle.write(f">seq{index} key={key}\n{sequence}\n")
    return len(rows) + 1


#: Rows carrying this key were not paired to anything by ColabFold.
UNPAIRED_KEY = "-1"


def read_msa_csv(csv_path):
    """[(pairing key, sequence)] from one cached alignment, query first."""
    import csv

    rows = []
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = (row.get("sequence") or "").strip()
            if sequence:
                rows.append(((row.get("key") or "").strip(), sequence))
    if not rows:
        raise UnsupportedByAlphaFold(f"{csv_path} contains no sequences")
    return rows


def _alignment_width(sequence: str) -> int:
    """Columns this sequence occupies, ignoring lowercase insertions.

    a3m's rule: an uppercase letter or a gap is a column of the alignment,
    a lowercase letter is an insertion *between* columns and occupies none.
    Padding a chain's slot requires the column count, not the string length.
    """
    return sum(1 for character in sequence if not character.islower())


def check_alignment_widths(rows, source: str = "") -> int:
    """Every row must occupy the same number of columns. Returns that width.

    Worth its own check because of how it fails otherwise. AlphaFold2 builds
    its deletion matrix by stacking the rows into one array, so a ragged
    alignment surfaces as

        ValueError: setting an array element with a sequence. The requested
        array has an inhomogeneous shape after 1 dimensions.

    from inside numpy, naming neither the file nor the row. That error cost
    real time to trace back to a malformed fixture, and a user hitting it on
    a cached alignment would have nothing at all to go on.
    """
    widths = {}
    for index, (_, sequence) in enumerate(rows):
        widths.setdefault(_alignment_width(sequence), index)
    if len(widths) > 1:
        expected = _alignment_width(rows[0][1])
        bad_width, bad_index = next(
            (w, i) for w, i in widths.items() if w != expected
        )
        raise UnsupportedByAlphaFold(
            f"{source or 'this alignment'} is ragged: row 0 spans {expected} "
            f"columns but row {bad_index} spans {bad_width}. Every row of an "
            f"a3m must align to the query, counting gaps but not lowercase "
            f"insertions."
        )
    return next(iter(widths), 0)


def paired_a3m(chains, query_names=None) -> str:
    """Combine per-chain alignments into one paired a3m for a multimer.

    This is the question left open when the format bridge was written, and
    the answer came from measuring real cache files rather than reasoning
    about them. The CSV `key` column is **ColabFold's pairing index**: a
    dense 0..N-1 integer assigned across the paired block, with `-1` for
    rows that pair with nothing. Measured on a real two-chain case, both
    chains carried exactly 6,077 non-`-1` keys and **all 6,077 were shared**,
    so rows with equal keys are the same organism's homologue in each chain
    and pair directly.

    It is emphatically *not* an NCBI taxon id, despite looking like one, and
    must not be described as such anywhere a reader might believe it.

    Why pairing matters: AlphaFold2-multimer infers which chains contact
    which by seeing how their alignments co-vary *within* an organism.
    Hand it unpaired alignments and it still returns a structure -- a
    confident one -- built without the signal that makes multimer prediction
    work at all.

    The layout is ColabFold's: a `#lengths\\tcardinalities` header, the
    concatenated queries, then one concatenated row per shared key, then
    each chain's unpaired rows with the other chains' slots left as gaps.
    """
    if not chains:
        raise UnsupportedByAlphaFold("a multimer needs at least one chain")

    for index, rows in enumerate(chains):
        check_alignment_widths(rows, f"chain {index}")
    queries = [rows[0][1] for rows in chains]
    widths = [_alignment_width(query) for query in queries]
    names = list(query_names or []) or [f"chain{i}" for i in range(len(chains))]

    # Which keys every chain has. Pairing is only meaningful where all of
    # them do -- a key present in two chains of three pairs those two and
    # leaves a hole, which AlphaFold2 reads as a gap rather than as absence.
    by_key = []
    for rows in chains:
        mapping = {}
        for key, sequence in rows[1:]:
            if key != UNPAIRED_KEY and key not in mapping:
                mapping[key] = sequence
        by_key.append(mapping)

    shared = set(by_key[0])
    for mapping in by_key[1:]:
        shared &= set(mapping)
    # Numeric order, so the output is stable and diffable rather than
    # dependent on set iteration order.
    ordered = sorted(shared, key=lambda k: (len(k), k))

    lines = [
        "#" + ",".join(str(w) for w in widths) + "\t" + ",".join("1" for _ in widths),
        ">" + "\t".join(names),
        "".join(queries),
    ]

    for key in ordered:
        lines.append(f">pair_{key}")
        lines.append("".join(mapping[key] for mapping in by_key))

    for index, rows in enumerate(chains):
        for position, (key, sequence) in enumerate(rows[1:], start=1):
            if key != UNPAIRED_KEY and key in shared:
                continue  # already emitted in the paired block
            slots = ["-" * width for width in widths]
            slots[index] = sequence
            lines.append(f">{names[index]}_unpaired_{position}")
            lines.append("".join(slots))

    return "\n".join(lines) + "\n"


def a3m_is_lossless(csv_path, a3m_path) -> bool:
    """Whether every sequence survived the conversion unchanged, case included.

    Exists because the failure this guards against is silent: flattened case
    produces a valid a3m that AlphaFold2 reads happily and folds slightly
    worse, with nothing in any log to say so.
    """
    import csv

    with open(csv_path, newline="") as handle:
        original = sorted(
            (row.get("sequence") or "").strip()
            for row in csv.DictReader(handle)
            if (row.get("sequence") or "").strip()
        )

    converted = []
    with open(a3m_path) as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith(">"):
                converted.append(line)
    return original == sorted(converted)


class AlphaFold2Predictor(Predictor):
    """Protein structure prediction with AlphaFold2 and AlphaFold2-multimer."""

    name = "alphafold2"
    role = "Protein structure prediction (needs its own virtualenv)"
    paper_section = "2.4"
    farm_prefix = "af2_farm"

    # Proteins only. No small_molecule, and the omission is the point: there
    # is no ligand pathway in AlphaFold2 at all, so a user who asks for it on
    # a small-molecule row has asked for something impossible and should be
    # told, not silently rerouted to Boltz-2 and given a result attributed to
    # the wrong backend.
    ligand_types = ("protein",)

    # Not a pyproject extra: the Alliance wheelhouse build is not on PyPI, so
    # `pip install ln3d-pipeline[alphafold]` could not work off-cluster and
    # would be a promise this project cannot keep.
    extra = ""
    environment = ExecutionEnvironment.VENV

    #: Either distribution satisfies this connector: both install the
    #: `alphafold` package, and only their data pipelines differ.
    DISTRIBUTIONS = ("alphafold_colabfold", "alphafold")

    @property
    def venv(self) -> Path:
        return Path(cluster_settings.ALPHAFOLD2_VENV).expanduser()

    def _installed_version(self):
        for distribution in self.DISTRIBUTIONS:
            found = venv_distribution_version(self.venv, distribution)
            if found:
                return found
        return None

    @property
    def params(self) -> Path:
        return Path(cluster_settings.ALPHAFOLD2_PARAMS).expanduser()

    @property
    def databases(self) -> Path:
        return Path(cluster_settings.ALPHAFOLD2_DATABASES).expanduser()

    def resources(self) -> FarmResources:
        # Read when called rather than at import, so a test or a caller that
        # overrides a setting is not ignored -- see cluster_settings' header.
        return FarmResources(
            cpus_per_task=cluster_settings.ALPHAFOLD2_CPUS_PER_TASK,
            mem=cluster_settings.ALPHAFOLD2_MEM_PER_TASK,
            runtime=cluster_settings.ALPHAFOLD2_RUNTIME,
            gpu_spec=cluster_settings.ALPHAFOLD2_GPU_SPEC,
        )

    def supports(self, ligand_type, msa_mode: str = MSA_MODE_REUSE) -> Tuple[bool, str]:
        """Whether this backend can model a case, and why not when it cannot.

        Returns a reason rather than just False because every caller needs
        to explain the refusal to someone -- `ln3dp-check` to a user reading
        a report, the router to a log.
        """
        if msa_mode not in MSA_MODES:
            return False, (
                f"unknown MSA mode {msa_mode!r}; expected one of {', '.join(MSA_MODES)}"
            )
        kind = str(ligand_type) if ligand_type else ""
        if kind and kind not in self.ligand_types:
            return False, (
                f"AlphaFold2 models proteins only, and this case's ligand is "
                f"{kind!r}. There is no small-molecule or nucleic-acid pathway in "
                f"AlphaFold2 -- use Boltz-2 for this row."
            )
        return True, ""

    def missing_requirements(self, msa_mode: str = MSA_MODE_REUSE) -> Iterable[str]:
        """Everything needed but absent, so one report can list them together."""
        if venv_python(self.venv) is None:
            yield f"no virtualenv at {self.venv}"
        elif self._installed_version() is None:
            yield f"virtualenv at {self.venv} has no alphafold installed"
        if not self.params.is_dir():
            yield f"no model parameters at {self.params}"
        if msa_mode == MSA_MODE_NATIVE and not self.databases.is_dir():
            yield f"no sequence databases at {self.databases} (needed only in native MSA mode)"

    def availability(self) -> Availability:
        missing = list(self.missing_requirements())
        version = self._installed_version()
        remedy = (
            "module load python/3.11.5\n"
            f"    virtualenv --no-download {self.venv}\n"
            f"    {self.venv}/bin/pip install --no-index alphafold_colabfold==2.3.4\n"
            "    NOT `alphafold==2.3.2`: its pins are uninstallable on Python 3.11\n"
            "    (dm-tree 0.1.6 has no cp311 build; tensorflow 2.11 and scipy 1.7 are\n"
            "    not in the wheelhouse). alphafold_colabfold is the same weights with\n"
            "    ColabFold's data pipeline, and is built for precomputed MSAs.\n"
            "    Keep it OUT of this project's venv: it resolves to numpy 2.4 /\n"
            "    scipy 1.17, and Boltz-2 here runs on numpy 1.26 / scipy 1.13.\n"
            f"    Download the CC BY 4.0 parameters (~3.8 GB) to {self.params} on a\n"
            "    LOGIN node; compute nodes have no internet.\n"
            "    Override these with LN3DP_ALPHAFOLD2_VENV and LN3DP_ALPHAFOLD2_PARAMS."
        )
        detail = self.role
        if missing:
            detail = f"{self.role}; missing: {'; '.join(missing)}"
        return Availability(
            name=self.name,
            installed=not missing,
            version=version or "",
            detail=detail,
            remedy=remedy,
        )
