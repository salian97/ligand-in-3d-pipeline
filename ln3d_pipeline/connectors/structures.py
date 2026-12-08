"""
Find an existing structure for a target before predicting one (paper section 2.4).

Section 2.4 describes an experimental-first hierarchy: use a solved structure
where one exists, a predicted one where it does not, and a homology model as
the last resort. This module implements that hierarchy against three public
web services.

    RCSB PDB / PDBe    experimental structures        rank 1
    AlphaFold DB       predicted structures           rank 2
    SWISS-MODEL        homology models                rank 3

None of these is installed software. They are HTTP APIs, which makes this the
cheapest capability in the pipeline -- no licence, no GPU, nothing to compile
-- and also the one with a hard operational constraint: **compute nodes have
no internet**, so retrieval runs on a login node, beside MSA precompute, which
exists for exactly the same reason.

Why the hierarchy is keyed on UniProt accession: every one of the 18,932
target identifiers in the historical DrugBank run is a UniProt accession, and
all three services are addressable by one. A target identified some other way
(the example database has `PDB-1MEL-2`) has no accession to look up and is
reported as such rather than guessed at.

## The part that is easy to get wrong

A service asked for accession P00698 returns a structure of *that protein*,
which is not the same as a structure of *the sequence you asked about*.
UniProt's P00698 is the 147-residue lysozyme precursor, signal peptide
included; the mature protein a study actually works with is residues 19-147.
Hand the precursor to a docking program and it will dock the signal peptide.

So a hit is never returned bare. `check_against_query` sets `query_match` and
`query_coverage` on every hit, by one of two routes depending on what the
service sends:

* **The service sends a sequence** (AlphaFold does): compare it directly.
* **The service sends a residue range** (the PDB does): locate the query
  inside the canonical UniProt sequence, then compare that span against the
  range the structure covers. The reference comes from `UniProtSource`,
  fetched only when it would change the verdict.

The second route is the one that matters, and it was nearly left out. PDBe's
`best_structures` returns a resolution, a method and a range -- and no amino
acids at all. Judging fit only by comparing sequences left every experimental
hit unchecked, which is every hit for essentially the whole DrugBank set,
since the hierarchy prefers experimental structures and all 18,932 targets
are UniProt accessions. The check existed and never fired where it was
needed.

What it catches, measured against real targets on 2026-12-08: ABL1 (P00519)
is 1130 residues and its best solved structure spans 6-512, so a retrieved
structure would have covered **44.9%** of the protein, silently. Hen lysozyme
is the opposite case and equally worth getting right -- query and reference
differ, but the structure spans exactly the mature protein, so it is a full
match rather than a partial one.

A poor fit is recorded, never rejected here. Whether 44.9% coverage is usable
depends on where the binding site sits and on what the study is for, and
those are not questions this module can answer.
"""

import time
from dataclasses import dataclass, replace
from datetime import date
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ln3d_pipeline.connectors.base import (
    Availability,
    Connector,
    ExecutionEnvironment,
    module_is_importable,
)

#: Sent on every request. Deliberately generic: these are public services, a
#: polite client identifies the software, and the person running it is nobody
#: else's business.
USER_AGENT = "ln3d-pipeline/0.1 (structure retrieval)"

#: Public services get one request at a time with a timeout, and a short
#: backoff between retries. None of this is tuned for speed -- a run retrieves
#: a few thousand structures once, and being a bad client of a free service
#: that the whole field depends on is not a trade worth making.
TIMEOUT_SECONDS = 30
RETRIES = 3
BACKOFF_SECONDS = 2.0


class StructureUnavailable(Exception):
    """No structure for this accession at this source. Not an error."""


class HttpError(RuntimeError):
    """A request that did not succeed, carrying the status when there was one.

    A RuntimeError subclass so that every existing `except RuntimeError`
    keeps working unchanged. What it adds is the one thing callers could not
    previously know: **whether asking again could ever give a different
    answer.** Without that, a caller caching the failure cannot tell a
    permanently unknown accession from a service that was briefly busy, and
    will cache "unknown" for both.
    """

    def __init__(self, message: str, status: Optional[int] = None,
                 retry_after: Optional[float] = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after

    @property
    def is_permanent(self) -> bool:
        """Whether this answer will be the same tomorrow.

        A 4xx other than 429 is the service rejecting the *question* --
        UniProt answers 400 for an accession it does not recognise -- and
        that is a durable fact worth remembering. Everything else (5xx, 429,
        a timeout, a dropped connection) is about the moment.
        """
        if self.status is None:
            return False
        return 400 <= self.status < 500 and self.status != 429


# --------------------------------------------------------------------------
# What a retrieval returns
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StructureHit:
    """One candidate structure, with enough provenance to defend using it.

    Every field beyond `source`/`identifier`/`url` is optional because the
    three services report different things: the PDB has a resolution and an
    experimental method, AlphaFold has a pLDDT, SWISS-MODEL has a QMEANDisCo
    and a template. Forcing them into one shape would mean inventing values.
    """

    source: str
    identifier: str
    url: str
    format: str

    #: How the structure was obtained: "X-ray diffraction", "AlphaFold
    #: Monomer v2.0 pipeline", "homology model (template 1abc.1.A)".
    method: Optional[str] = None
    #: Angstroms. Experimental structures only; lower is better.
    resolution: Optional[float] = None
    #: The service's own confidence: AlphaFold pLDDT (0-100) or SWISS-MODEL
    #: QMEANDisCo (0-1). Not comparable across sources, which is why the
    #: hierarchy is ordered by source rather than by this number.
    confidence: Optional[float] = None
    #: Fraction of the reference sequence the structure covers, as reported.
    coverage: Optional[float] = None
    #: Sequence identity to the reference, as reported (0-1).
    identity: Optional[float] = None
    #: The residue range of the UniProt entry this structure spans, 1-based
    #: and inclusive. This is what catches a signal peptide.
    uniprot_range: Optional[Tuple[int, int]] = None
    #: The sequence the service says this structure is of, where it says.
    sequence: Optional[str] = None

    retrieved: str = ""
    #: Set by check_against_query: how the structure relates to the sequence
    #: the pipeline asked about. None means it was never checked.
    query_match: Optional[str] = None
    #: Fraction of the *query* sequence this structure actually covers.
    #: Distinct from `coverage`, which services report against their own
    #: reference: PDBe calls 1opl 0.449 of UniProt P00519, and that happens
    #: to equal its fraction of our query only because our query is the whole
    #: canonical sequence. For a mature protein or a construct the two differ.
    query_coverage: Optional[float] = None

    @property
    def is_experimental(self) -> bool:
        return self.source == "pdb"


#: Values `StructureHit.query_match` can take, worst to best.
QUERY_MATCH_UNCHECKED = None
QUERY_MATCH_MISMATCH = "mismatch"
QUERY_MATCH_PARTIAL = "query_is_substring"
QUERY_MATCH_SUPERSET = "query_contains_structure"
QUERY_MATCH_EXACT = "exact"


def _fit_from_range(
    hit: StructureHit, query: str, reference: str
) -> Tuple[Optional[float], str]:
    """Judge fit from residue ranges, for a source that sends no sequence.

    This is the PDB path, and it is the one that matters: PDBe's
    `best_structures` returns a resolution, a method and a UniProt residue
    range, but no amino acids at all. Judging fit only by comparing sequences
    would leave every experimental hit unchecked -- which is every hit for
    essentially the whole DrugBank set, since the hierarchy prefers
    experimental structures and all 18,932 targets are UniProt accessions.

    The arithmetic is only meaningful once the query is located *inside* the
    canonical sequence, because the service's range is in UniProt numbering
    and the query may be a mature protein or a construct with numbering of
    its own. Hen lysozyme: UniProt P00698 is 147 residues, the mature protein
    is residues 19-147, and PDBe reports 2vb1 as spanning "19-147". Those
    numbers only agree because both are expressed in UniProt coordinates.
    """
    start = reference.find(query)
    if start < 0:
        # The query is not a sub-sequence of this entry's canonical form: a
        # different isoform, a mutant, or the wrong accession. Comparing
        # ranges across two numbering schemes would be meaningless.
        return None, QUERY_MATCH_MISMATCH

    query_start, query_end = start + 1, start + len(query)
    covered_start, covered_end = hit.uniprot_range

    overlap = max(0, min(covered_end, query_end) - max(covered_start, query_start) + 1)
    coverage = overlap / len(query)

    if overlap == 0:
        return 0.0, QUERY_MATCH_MISMATCH
    if coverage >= 1.0:
        exact = (covered_start, covered_end) == (query_start, query_end)
        return 1.0, QUERY_MATCH_EXACT if exact else QUERY_MATCH_PARTIAL
    return coverage, QUERY_MATCH_SUPERSET


def check_against_query(
    hit: StructureHit, query_sequence: str, reference_sequence: str = ""
) -> StructureHit:
    """Record how a hit relates to the sequence we asked about.

    Two routes to the same verdict, because the services differ in what they
    send. Where the hit carries a sequence (AlphaFold does), the sequences are
    compared directly. Where it does not but carries a UniProt range (the PDB
    does), the range is compared against where `query_sequence` sits inside
    `reference_sequence` -- the canonical UniProt sequence, which the caller
    fetches. One vocabulary either way, so a consumer never has to ask which
    route produced the verdict.

    Returns a new hit with `query_match` set; the original is untouched,
    since a hit is frozen and may be held by a caller comparing candidates.

    The four outcomes exist because they call for different actions, and
    collapsing them into a boolean would throw away the distinction:

    * `exact` -- use it.
    * `query_is_substring` -- the structure covers more than we asked for.
      The lysozyme case: our 129-residue mature protein inside UniProt's
      147-residue precursor. Usable after trimming, which is a decision for
      the stage that consumes this, not for the retrieval layer.
    * `query_contains_structure` -- the structure covers less than we asked
      for. A fragment, or a construct missing a domain. Often not usable.
    * `mismatch` -- neither contains the other. Probably a different isoform,
      a different species, or the wrong accession entirely.

    A hit that can be judged by neither route is left unchecked rather than
    assumed good, because "we did not look" and "we looked and it matched"
    must not read the same downstream.
    """
    if not query_sequence:
        return hit
    query = query_sequence.strip().upper()

    if not hit.sequence:
        if hit.uniprot_range and reference_sequence:
            coverage, verdict = _fit_from_range(
                hit, query, reference_sequence.strip().upper()
            )
            return replace(hit, query_match=verdict, query_coverage=coverage)
        return hit

    structure_seq = hit.sequence.strip().upper()

    if structure_seq == query:
        verdict, covered = QUERY_MATCH_EXACT, 1.0
    elif query in structure_seq:
        # The structure contains the whole query and more: all of what we
        # asked about is present, so coverage of the query is complete.
        verdict, covered = QUERY_MATCH_PARTIAL, 1.0
    elif structure_seq in query:
        verdict, covered = QUERY_MATCH_SUPERSET, len(structure_seq) / len(query)
    else:
        verdict, covered = QUERY_MATCH_MISMATCH, 0.0

    return replace(hit, query_match=verdict, query_coverage=covered)


# --------------------------------------------------------------------------
# HTTP, kept behind one seam so tests never touch the network
# --------------------------------------------------------------------------


class HttpClient:
    """The one place this module talks to the internet.

    A class rather than bare functions so a test can substitute a fake
    without monkeypatching module globals, and so the retry and backoff
    policy lives in exactly one place instead of in each source.
    """

    #: Longest we will honour a Retry-After for. A service is free to ask for
    #: an hour; a survey is not free to hang for one.
    max_retry_after: float = 90.0

    def __init__(self, timeout: int = TIMEOUT_SECONDS, retries: int = RETRIES,
                 backoff: float = BACKOFF_SECONDS, sleep: Callable[[float], None] = time.sleep,
                 max_retry_after: Optional[float] = None):
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self._sleep = sleep
        if max_retry_after is not None:
            self.max_retry_after = max_retry_after

    def _request(self, url: str, params: Optional[dict] = None):
        import requests  # imported here so --help works without the dependency

        last_error = None
        for attempt in range(self.retries):
            try:
                response = requests.get(
                    url, params=params, timeout=self.timeout,
                    headers={"User-Agent": USER_AGENT},
                )
            except Exception as exc:  # noqa: BLE001 - any transport failure is retryable
                last_error = exc
                self._sleep(self.backoff * (attempt + 1))
                continue

            # 404 means "this service has nothing for this accession", which
            # is the normal case for AlphaFold on a non-UniProt id and for
            # SWISS-MODEL on a well-solved protein. Retrying cannot help.
            if response.status_code == 404:
                raise StructureUnavailable(f"404 from {url}")
            if response.status_code < 400:
                return response

            status = response.status_code
            last_error = HttpError(f"HTTP {status} from {url}", status=status)
            # 5xx and 429 are worth another try; other 4xx are not.
            if status < 500 and status != 429:
                break

            # Honour Retry-After rather than our own backoff when the service
            # states one. UniProt answers 429 with "Retry-After: 60", and
            # sleeping 2 seconds instead is not a retry -- it is a second
            # violation, and it is how a client gets itself blocked. Capped so
            # one unlucky header cannot wedge a run for an hour.
            wait = self.backoff * (attempt + 1)
            stated = self._retry_after(response)
            if stated is not None:
                last_error.retry_after = stated
                wait = min(stated, self.max_retry_after)
            self._sleep(wait)

        raise HttpError(
            f"giving up on {url}: {last_error}",
            status=getattr(last_error, "status", None),
            retry_after=getattr(last_error, "retry_after", None),
        )

    @staticmethod
    def _retry_after(response) -> Optional[float]:
        """Seconds the service asked us to wait, if it said."""
        raw = response.headers.get("Retry-After")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            # The header may also be an HTTP date. Not worth parsing: the
            # caller's own backoff is a safe fallback.
            return None

    def get_json(self, url: str, params: Optional[dict] = None):
        return self._request(url, params).json()

    def get_text(self, url: str, params: Optional[dict] = None) -> str:
        return self._request(url, params).text

    def get_bytes(self, url: str) -> bytes:
        return self._request(url).content


# --------------------------------------------------------------------------
# The sources
# --------------------------------------------------------------------------


class StructureSource(Connector):
    """A service that can supply a structure for a UniProt accession.

    A third kind of connector, beside Predictor and Validator, because it is
    neither: it runs no scheduler job and reads no finished structure. It
    answers one question -- "does a structure for this already exist?" --
    which is what lets the pipeline avoid predicting something the world has
    already solved.
    """

    #: Lower is tried first. The order *is* paper section 2.4's hierarchy.
    rank: int = 0
    paper_section = "2.4"
    environment = ExecutionEnvironment.IN_PROCESS

    def __init__(self, http: Optional[HttpClient] = None):
        self.http = http or HttpClient()

    def find(self, accession: str) -> List[StructureHit]:
        """Candidate structures for this accession, best first.

        An empty list means this source has nothing, which is ordinary and
        not an error -- it is how the hierarchy falls through to the next
        source.
        """
        raise NotImplementedError

    def download(self, hit: StructureHit) -> bytes:
        return self.http.get_bytes(hit.url)

    def availability(self) -> Availability:
        """Reachability is deliberately *not* probed.

        `ln3dp-doctor` has to stay fast enough to run casually, and three
        network round trips on every invocation would make it slow and make
        its output depend on whether the user happens to be on a login node.
        So this reports what the source needs, and a run on a compute node
        fails loudly at retrieval time with a message that says why.
        """
        ok = module_is_importable("requests")
        return Availability(
            name=self.name,
            installed=ok,
            version="web API" if ok else None,
            detail=f"{self.role}; needs internet (login node, not a compute node)",
            remedy="pip install requests   # a core dependency; should already be present",
        )


class PDBStructureSource(StructureSource):
    """Experimental structures, via PDBe's SIFTS mapping.

    Uses PDBe's `best_structures` endpoint rather than building an RCSB
    search query, because that endpoint already answers the exact question
    section 2.4 asks: for this UniProt accession, which solved structures
    exist, and which is best? It returns them pre-ranked, each with its
    resolution, experimental method, and -- the part that matters most here
    -- the UniProt residue range it actually spans.
    """

    name = "pdb"
    role = "Experimental structures (RCSB PDB via PDBe SIFTS)"
    rank = 1

    MAPPING_URL = "https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{accession}"
    DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.cif"

    def find(self, accession: str) -> List[StructureHit]:
        try:
            payload = self.http.get_json(self.MAPPING_URL.format(accession=accession))
        except StructureUnavailable:
            return []

        today = date.today().isoformat()
        hits = []
        for entry in payload.get(accession, []):
            pdb_id = entry.get("pdb_id")
            if not pdb_id:
                continue
            start, end = entry.get("unp_start"), entry.get("unp_end")
            hits.append(StructureHit(
                source=self.name,
                identifier=f"{pdb_id}_{entry.get('chain_id', '')}".rstrip("_"),
                url=self.DOWNLOAD_URL.format(pdb_id=pdb_id),
                format="cif",
                method=entry.get("experimental_method"),
                resolution=entry.get("resolution"),
                coverage=entry.get("coverage"),
                uniprot_range=(start, end) if start and end else None,
                retrieved=today,
            ))
        return hits


class AlphaFoldStructureSource(StructureSource):
    """Predicted structures from the AlphaFold Protein Structure Database.

    The prediction endpoint is used rather than constructing a filename like
    `AF-P00698-F1-model_v4.cif`, because the model version advances: this
    accession is on v6 as of December 2026, and a guessed v4 URL would
    silently fetch a superseded model or 404.
    """

    name = "afdb"
    role = "Predicted structures (AlphaFold Protein Structure Database)"
    rank = 2

    PREDICTION_URL = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"

    def find(self, accession: str) -> List[StructureHit]:
        try:
            payload = self.http.get_json(self.PREDICTION_URL.format(accession=accession))
        except StructureUnavailable:
            return []

        today = date.today().isoformat()
        hits = []
        for entry in payload or []:
            url = entry.get("cifUrl") or entry.get("pdbUrl")
            if not url:
                continue
            hits.append(StructureHit(
                source=self.name,
                identifier=entry.get("modelEntityId", accession),
                url=url,
                format="cif" if url.endswith(".cif") else "pdb",
                method=entry.get("toolUsed"),
                # globalMetricValue is mean pLDDT, 0-100.
                confidence=entry.get("globalMetricValue"),
                sequence=entry.get("sequence"),
                retrieved=today,
            ))
        return hits


class SwissModelStructureSource(StructureSource):
    """Homology models from the SWISS-MODEL Repository.

    Retrieval only. The Repository serves models that have already been
    built; SWISS-MODEL's documented route for *requesting a new* model is its
    web form, with no public submission API. Section 2.4 uses SWISS-MODEL for
    targets absent from AlphaFold DB, so this covers part of that claim and
    not all of it -- which is worth stating plainly in the paper rather than
    leaving a reader to discover it.
    """

    name = "swissmodel"
    role = "Homology models (SWISS-MODEL Repository, retrieval only)"
    rank = 3

    REPOSITORY_URL = "https://swissmodel.expasy.org/repository/uniprot/{accession}.json"

    def find(self, accession: str) -> List[StructureHit]:
        try:
            payload = self.http.get_json(
                self.REPOSITORY_URL.format(accession=accession) + "?provider=swissmodel"
            )
        except StructureUnavailable:
            return []

        result = (payload or {}).get("result") or {}
        today = date.today().isoformat()

        hits = []
        for model in result.get("structures", []):
            url = model.get("coordinates")
            if not url:
                continue
            template = model.get("template")
            start, end = model.get("from"), model.get("to")
            hits.append(StructureHit(
                source=self.name,
                identifier=f"{template}/{start}-{end}" if template else accession,
                url=url,
                format="pdb",
                method=f"homology model (template {template})" if template else "homology model",
                # QMEANDisCo, averaged per residue. Preferred over the entry's
                # GMQE because GMQE folds coverage into its score, and
                # coverage is already a field of its own here -- one number
                # meaning two things would make the two incomparable.
                confidence=(model.get("qmean") or {}).get("avg_local_score"),
                coverage=model.get("coverage"),
                identity=_as_fraction(model.get("identity")),
                uniprot_range=(start, end) if start and end else None,
                # Deliberately no `sequence`. The Repository's `sequence` is
                # the *reference* UniProt sequence, not the stretch this
                # model covers -- P00519's best model spans residues 62-512
                # of 1130. Passing the reference through would make
                # check_against_query report an exact match for a model
                # covering 40% of the target, which is precisely the error
                # this module exists to prevent. Fit is judged from
                # `coverage` and `uniprot_range` instead.
                retrieved=today,
            ))
        return hits


class UniProtSource(Connector):
    """The canonical sequence behind an accession.

    Not a StructureSource -- it supplies no structure. It exists because the
    PDB path cannot judge fit without it: PDBe reports which UniProt residues
    a structure spans, and that range only becomes meaningful once we know
    where the pipeline's own query sequence sits inside the same entry.

    It is also the first piece of paper section 2.2's validation claim, which
    is why it is registered in its own right rather than buried as a helper.
    """

    name = "uniprot"
    role = "Canonical sequences and target metadata (UniProt)"
    paper_section = "2.2, 2.4"
    environment = ExecutionEnvironment.IN_PROCESS

    ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json?fields=sequence"
    SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"

    #: Accessions per batch request. UniProt rate-limits per IP, and on a
    #: shared login node that IP is the whole cluster's -- so the quota is
    #: not ours to spend. 100 turns a 2,790-target survey from 2,790
    #: requests into 28.
    BATCH_SIZE = 100

    def __init__(self, http: Optional[HttpClient] = None):
        self.http = http or HttpClient()
        self._cache: Dict[str, Optional[str]] = {}

    def prefetch(self, accessions) -> int:
        """Load many canonical sequences in a handful of requests.

        Added after measuring what the one-at-a-time path actually did:
        **seven of eight concurrent requests came back 429**, each burning
        three retries before giving up, and the resulting `None` was then
        cached as though UniProt had said the accession did not exist. A
        2,790-target survey took an hour and judged almost nothing.

        Returns the number of sequences now cached. Unknown accessions are
        simply absent from the response; they are left uncached so that
        `sequence()` can ask about them individually and learn whether they
        are genuinely unknown or merely missing from a batch.
        """
        wanted = []
        for accession in accessions:
            key = (accession or "").strip()
            if key and key not in self._cache and key not in wanted:
                wanted.append(key)

        loaded = 0
        for start in range(0, len(wanted), self.BATCH_SIZE):
            chunk = wanted[start:start + self.BATCH_SIZE]
            query = " OR ".join(f"accession:{a}" for a in chunk)
            try:
                text = self.http.get_text(
                    self.SEARCH_URL,
                    params={"query": query, "fields": "accession,sequence",
                            "format": "tsv", "size": 500},
                )
            except (StructureUnavailable, RuntimeError):
                # A failed batch is not evidence about any accession in it.
                # Leave them uncached; the per-accession path will try again.
                continue

            for line in text.splitlines()[1:]:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                accession, sequence = parts[0].strip(), parts[-1].strip()
                if accession and sequence:
                    self._cache[accession] = sequence
                    loaded += 1
        return loaded

    def sequence(self, accession: str) -> Optional[str]:
        """The canonical sequence, or None if there isn't one to be had.

        Cached per instance: a run resolves many pairs against the same
        handful of targets, and asking a public service the same question
        18,932 times would be both slow and rude.

        Every failure returns None rather than raising. An unknown accession
        answers **400**, not 404 -- UniProt rejects it as a malformed query
        rather than reporting it missing -- so the two cannot be told apart
        from here. That is tolerable only because the consequence is narrow:
        no sequence means the fit stays *unchecked*, which is already an
        outcome the caller handles, and never means a bad fit is passed off
        as a good one.
        """
        if accession in self._cache:
            return self._cache[accession]

        try:
            payload = self.http.get_json(self.ENTRY_URL.format(accession=accession))
            found = (payload or {}).get("sequence", {}).get("value") or None
        except StructureUnavailable:
            found = None                      # 404: a durable fact
        except HttpError as exc:
            if not exc.is_permanent:
                # A 429 or a 5xx says nothing about this accession. Caching
                # None here would make one busy moment permanent for the life
                # of the process -- every later lookup would return the
                # cached failure without ever asking again.
                return None
            found = None
        except RuntimeError:
            return None                       # unknown shape; assume nothing

        self._cache[accession] = found
        return found

    def availability(self) -> Availability:
        ok = module_is_importable("requests")
        return Availability(
            name=self.name,
            installed=ok,
            version="web API" if ok else None,
            detail=f"{self.role}; needs internet (login node, not a compute node)",
            remedy="pip install requests   # a core dependency; should already be present",
        )


def _as_fraction(value) -> Optional[float]:
    """SWISS-MODEL reports identity as a percentage; we store fractions.

    Normalised here rather than at the point of use so that `identity` means
    one thing across all three sources, whatever each of them sends.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number / 100.0 if number > 1.0 else number


# --------------------------------------------------------------------------
# The hierarchy
# --------------------------------------------------------------------------

#: Section 2.4's hierarchy, in order. Constructed per call rather than as a
#: module-level singleton so each gets its own HttpClient.
SOURCE_CLASSES: Tuple[type, ...] = (
    PDBStructureSource,
    AlphaFoldStructureSource,
    SwissModelStructureSource,
)


def default_sources(http: Optional[HttpClient] = None) -> List[StructureSource]:
    """The hierarchy, rank order, sharing one HTTP client."""
    client = http or HttpClient()
    return sorted((cls(client) for cls in SOURCE_CLASSES), key=lambda s: s.rank)


def resolve_structure(
    accession: str,
    query_sequence: str = "",
    sources: Optional[Sequence[StructureSource]] = None,
    uniprot: Optional[UniProtSource] = None,
) -> Optional[StructureHit]:
    """The best available structure for one target, or None.

    Walks the hierarchy in rank order and returns the first source's best
    hit. It stops at the first source that has anything, rather than
    gathering every candidate and scoring them together, because the ranking
    across sources is categorical: section 2.4 prefers a mediocre
    experimental structure to an excellent prediction, and that preference
    cannot be expressed as a number comparable between a 2.8 A resolution
    and a pLDDT of 94.

    A source that raises is skipped rather than aborting the hierarchy -- one
    service being down should degrade the result, not fail the run.
    """
    for source in (sources if sources is not None else default_sources()):
        try:
            hits = source.find(accession)
        except Exception:  # noqa: BLE001 - a dead service must not stop the others
            continue
        if not hits:
            continue
        return check_against_query(
            hits[0], query_sequence,
            _reference_for(hits[0], accession, query_sequence, uniprot),
        )
    return None


def _reference_for(
    hit: StructureHit, accession: str, query_sequence: str,
    uniprot: Optional[UniProtSource],
) -> str:
    """The canonical sequence, fetched only when it would change the verdict.

    Deliberately lazy. A hit that carries its own sequence needs no reference,
    and one with no residue range cannot use a reference anyway -- so fetching
    unconditionally would add an API call per target that in those cases
    changes nothing. On the PDB path, which is nearly every target, it is the
    difference between a checked fit and an unchecked one.
    """
    if hit.sequence or not hit.uniprot_range or not query_sequence:
        return ""
    source = uniprot if uniprot is not None else UniProtSource()
    return source.sequence(accession) or ""


def resolve_all(
    accession: str,
    query_sequence: str = "",
    sources: Optional[Sequence[StructureSource]] = None,
    uniprot: Optional[UniProtSource] = None,
) -> Dict[str, List[StructureHit]]:
    """Every source's candidates, keyed by source name.

    For reporting and for deciding policy -- "how many of our targets have an
    experimental structure at all?" is a question about the whole hierarchy,
    not about the one structure that won.
    """
    found: Dict[str, List[StructureHit]] = {}
    shared = uniprot if uniprot is not None else UniProtSource()
    for source in (sources if sources is not None else default_sources()):
        try:
            hits = source.find(accession)
        except Exception:  # noqa: BLE001
            continue
        if hits:
            found[source.name] = [
                check_against_query(
                    h, query_sequence,
                    _reference_for(h, accession, query_sequence, shared),
                )
                for h in hits
            ]
    return found
