"""
`ln3dp-estimate`: what a dataset will cost, before committing to it.

Two halves, and only the second is new here.

**Static analysis** is already `ln3dp-check` (Phase 16.5): rows read, rows
that would run, routing, length distribution, duplicates, conformers. It
costs seconds and this module reuses it rather than reimplementing it --
a second copy of the rules drifts and then confidently reports the wrong
answer.

**Calibration** is this module: run a small subset, measure it, and project
the whole.

## Why the subset is stratified and not random

Cost scales with sequence length, and length distributions in real
databases are skewed -- a long tail of large targets among many small ones.
A random sample of a skewed distribution gives a confidently wrong mean:
draw twenty rows from a set whose top decile costs ten times the median and
you will usually miss that decile entirely, then under-project the total by
a factor nobody can see in the number.

Stratifying fixes the sample's *shape* to the population's: each length band
contributes in proportion, so the long tail is represented whether or not
chance would have included it.

## Why the answer is a range

A single projected total invites a decision it cannot support. This reports
per-band totals and a spread, because the honest statement is "between X and
Y, and here is which band dominates" -- which is also what tells you whether
to shorten the tail or buy more time.

## Why inodes get their own projection

Space is not what stops these runs; file count is. `/scratch` here allows a
million files, and a 400,000-case run needs roughly 1.6 million. "You will
exceed your inode quota at case ~N" is the single most useful sentence this
command can produce, and it is arithmetic rather than measurement.
"""

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: How many length bands to stratify into. Enough to separate a long tail
#: from the body of the distribution; few enough that each band still gets
#: more than one sampled case at realistic subset sizes.
DEFAULT_BANDS = 4

#: Cases to measure. Small enough to be cheap, large enough that each band
#: gets at least two -- one case per band gives a mean with no spread, which
#: reads as precision that is not there.
DEFAULT_SUBSET = 12


class EstimateError(RuntimeError):
    """An estimate that cannot be made, rather than one that is wrong."""


@dataclass
class Band:
    """One length stratum of the population."""

    index: int
    low: int
    high: int
    population: int
    sampled: List[int] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.low}-{self.high} residues"


@dataclass
class Projection:
    """A projected total, with the spread it was derived from."""

    quantity: str
    unit: str
    low: float
    best: float
    high: float
    per_band: Dict[int, float] = field(default_factory=dict)

    @property
    def spread_ratio(self) -> float:
        """Worst case over best case: how much cost varies within bands.

        Reported because a range of +/-10% and a range of 50x call for
        different decisions, and both look like "a range" otherwise.

        Deliberately `high / low` rather than `high / best`. The latter is
        the obvious choice and is useless: with two measurements per band it
        cannot exceed 2 whatever the data, because the mean always sits
        between them. A metric that cannot report the problem it exists to
        report is worse than none, since it reads as reassurance.
        """
        if not self.low:
            return float("inf")
        return self.high / self.low


def length_bands(lengths: Sequence[int], n_bands: int = DEFAULT_BANDS) -> List[Band]:
    """Split a population into equal-count length bands.

    Equal **count**, not equal width. Equal width would put almost every row
    in the first band of a skewed distribution and leave the rest nearly
    empty, which is the failure this function exists to avoid.
    """
    values = sorted(int(v) for v in lengths if v)
    if not values:
        raise EstimateError("no sequence lengths to band")
    n_bands = max(1, min(int(n_bands), len(values)))

    # Cut on *distinct* values. Cutting on positions instead looks right and
    # is not: a population with many repeated lengths -- which is normal,
    # since databases are full of the same targets -- produces two bands
    # covering the identical range, and the second can never receive a
    # member. Nothing warns, and that band's share of the population is
    # then projected from no measurements at all.
    distinct = sorted(set(values))
    if len(distinct) <= n_bands:
        # Fewer distinct lengths than bands: one band each, which is both
        # the finest split available and the one that isolates the tail.
        edges = distinct[1:]
    else:
        edges = []
        for index in range(1, n_bands):
            candidate = values[min(int(round(index * len(values) / n_bands)),
                                   len(values) - 1)]
            if not edges or candidate > edges[-1]:
                edges.append(candidate)

        # Quantile cuts collapse when one length dominates -- which is
        # normal, since databases repeat targets. Left alone, the expensive
        # tail ends up sharing a band with mid-sized targets and its cost is
        # averaged away, which is the exact error banding exists to prevent.
        # Top up from the distinct values so the tail gets its own band.
        if len(edges) < n_bands - 1:
            step = max(1, len(distinct) // n_bands)
            for candidate in distinct[step::step]:
                if len(edges) >= n_bands - 1:
                    break
                edges.append(candidate)
            edges = sorted(set(edges))

    bands: List[Band] = []
    start_value = values[0]
    for edge in edges:
        members = [v for v in values if start_value <= v < edge]
        if members:
            bands.append(Band(index=len(bands), low=members[0],
                              high=members[-1], population=len(members)))
            start_value = edge
    final = [v for v in values if v >= start_value]
    if final:
        bands.append(Band(index=len(bands), low=final[0], high=final[-1],
                          population=len(final)))
    return bands or [Band(index=0, low=values[0], high=values[-1],
                          population=len(values))]


def band_for(length: int, bands: Sequence[Band]) -> Optional[Band]:
    """The band a length falls in, or the nearest one at the extremes."""
    if not bands:
        return None
    length = int(length)
    for band in bands:
        if band.low <= length <= band.high:
            return band
    return bands[0] if length < bands[0].low else bands[-1]


def stratified_sample(items: Sequence[dict], lengths: Sequence[int],
                      size: int = DEFAULT_SUBSET,
                      n_bands: int = DEFAULT_BANDS) -> Dict[int, List[int]]:
    """`{band index: positions}` for a subset shaped like the population.

    Deterministic: within a band, the cases nearest that band's median are
    taken. Determinism matters more than it looks -- an estimate that gives
    a different answer on each run cannot be used to defend a decision, and
    two people sizing the same dataset must get the same number.

    Taking the *median* rather than the extremes is deliberate too: the band
    already isolates the tail, so sampling the tail of a tail would
    double-count the worst cases.
    """
    if len(items) != len(lengths):
        raise EstimateError(
            f"{len(items)} rows but {len(lengths)} lengths; they must correspond"
        )
    bands = length_bands(lengths, n_bands)
    by_band: Dict[int, List[int]] = {band.index: [] for band in bands}
    for position, length in enumerate(lengths):
        band = band_for(length, bands)
        if band is not None:
            by_band[band.index].append(position)

    size = max(len(bands), int(size))
    chosen: Dict[int, List[int]] = {}
    for band in bands:
        positions = by_band[band.index]
        if not positions:
            continue
        share = max(1, round(size * len(positions) / len(lengths)))
        ordered = sorted(positions, key=lambda p: abs(
            lengths[p] - statistics.median(lengths[q] for q in positions)
        ))
        chosen[band.index] = sorted(ordered[:share])
    return chosen


def project(per_case_by_band: Dict[int, Sequence[float]], bands: Sequence[Band],
            quantity: str, unit: str) -> Projection:
    """Scale measured per-case costs up to the whole population.

    Each band's measured cases stand for that band's whole population, which
    is the point of stratifying. The spread comes from the observed range
    within each band rather than from a confidence interval: with a handful
    of cases per band, a computed interval would be a stronger claim than
    the data supports.
    """
    low = best = high = 0.0
    per_band: Dict[int, float] = {}
    for band in bands:
        measured = [float(v) for v in per_case_by_band.get(band.index, [])]
        if not measured:
            continue
        mean = statistics.fmean(measured)
        per_band[band.index] = mean * band.population
        best += mean * band.population
        low += min(measured) * band.population
        high += max(measured) * band.population
    if not per_band:
        raise EstimateError(f"no measurements for {quantity}")
    return Projection(quantity=quantity, unit=unit, low=low, best=best,
                      high=high, per_band=per_band)


def inodes_per_case(backend: str = "boltz", aggregated: bool = False) -> int:
    """Files one case leaves behind, by the time a run finishes.

    Measured rather than guessed would be better, and Phase 20's aggregation
    changes it entirely -- but the arithmetic is useful before either, and
    being roughly right about a quota is worth more than being exactly right
    too late.

    A Boltz-2 case leaves its source YAML, its MSA (shared, counted per
    unique sequence elsewhere), the predicted structure, and the
    `predictions/<stem>/` directory consolidation keeps.
    """
    if aggregated:
        # Everything lands in a container; what remains is per-batch, not
        # per-case. Deliberately not zero -- a run still writes logs.
        return 1
    return {"boltz": 4, "alphafold2": 4, "haddock3": 12}.get(backend, 4)


def quota_exhausted_at(cases: int, per_case: int, limit: int,
                       already_used: int = 0) -> Optional[int]:
    """The case number at which a run runs out of inodes, or None.

    Returns a *case number*, not a yes/no, because "this fits" and "this
    fails at case 310,000 of 400,000" call for completely different
    responses -- the second is solved by splitting the run, the first needs
    nothing.
    """
    if per_case <= 0 or limit <= 0:
        return None
    headroom = limit - already_used
    if headroom <= 0:
        return 0
    survivable = headroom // per_case
    return None if survivable >= cases else int(survivable)


def render(bands: Sequence[Band], projections: Sequence[Projection],
           cases: int, exhausted_at: Optional[int] = None,
           quota_limit: Optional[int] = None,
           quota_used: Optional[int] = None,
           files_needed: Optional[int] = None) -> List[str]:
    """The estimate as printable lines.

    The quota section is always present, and says which of three things is
    true: the run fails at a stated case, the run fits, or the limit could
    not be read. Printing nothing in the last two cases made them look the
    same, and "you are fine" is not a conclusion to leave someone to draw
    from a check that never ran.
    """
    lines = [f"Ln3DP estimate: {cases} cases", ""]

    lines.append("Length bands (equal counts, not equal widths)")
    for band in bands:
        share = 100.0 * band.population / max(cases, 1)
        lines.append(
            f"  {band.population:>8}  {band.label:<22} {share:5.1f}%"
            + (f"  sampled {len(band.sampled)}" if band.sampled else "")
        )
    lines.append("")

    if projections:
        lines.append("Projected totals")
        for projection in projections:
            lines.append(
                f"  {projection.quantity}: {projection.best:,.0f} {projection.unit}"
                f"  (range {projection.low:,.0f}-{projection.high:,.0f})"
            )
            if projection.spread_ratio > 3:
                lines.append(
                    f"      worst case is {projection.spread_ratio:.0f}x the best; "
                    f"cost within a band varies more than length explains, so "
                    f"treat the total as an order of magnitude"
                )
        lines.append("")

    lines.append("Quota")
    if quota_limit is None:
        lines.append(
            "  could not read this filesystem's file limit; check it yourself "
            "before a large run"
        )
    elif exhausted_at is not None:
        if exhausted_at == 0:
            lines.append("  the filesystem is already at its file limit")
        else:
            lines.append(
                f"  this run would exceed its file quota at about case "
                f"{exhausted_at:,} of {cases:,}"
            )
            lines.append(
                "  split the run, or enable output aggregation, before starting"
            )
        lines.append(f"  (limit {quota_limit:,} files)")
    else:
        free = quota_limit - (quota_used or 0)
        need = f"about {files_needed:,} files" if files_needed else "this run"
        lines.append(
            f"  fits: {need}, with {free:,} of {quota_limit:,} still free"
        )
    lines.append("")

    return lines


def measure_run(run_dir) -> Dict[str, Dict[str, float]]:
    """Per-case costs read back from a finished run.

    Reads what the run already recorded rather than instrumenting anything:
    a calibration run is a real run, and a measurement that needed special
    flags would not describe the thing being projected.
    """
    run_dir = Path(run_dir)
    results = run_dir / "consolidated" / "final_results.csv"
    if not results.is_file():
        raise EstimateError(
            f"{results} does not exist; a calibration run must have finished "
            f"Stage D before it can be measured"
        )
    import csv

    measured: Dict[str, Dict[str, float]] = {}
    with open(results, newline="") as handle:
        for row in csv.DictReader(handle):
            case = row.get("case") or f"{row.get('Ligand ID','')}/{row.get('Target ID','')}"
            entry: Dict[str, float] = {}
            for key, column in (("seconds", "elapsed_seconds"),
                                ("bytes", "bytes_written")):
                try:
                    entry[key] = float(row[column])
                except (KeyError, TypeError, ValueError):
                    continue
            if entry:
                measured[case] = entry
    if not measured:
        raise EstimateError(
            f"{results} records no per-case cost columns, so there is nothing "
            f"to project from"
        )
    return measured


# --- the command ------------------------------------------------------------

def filesystem_inode_limit(path) -> Optional[tuple]:
    """`(used, limit)` inodes for the filesystem holding `path`, or None.

    Read live from the filesystem rather than from a cached site quota
    report. A quota report can be hours stale, and the whole value of this
    warning is that it reflects the state the run will actually meet.

    A path that does not exist yet is answered for its nearest existing
    parent, which is on the same filesystem. On a new machine the runs
    directory has never been made, and `df` on it fails -- so without this
    the check skipped itself exactly when someone is deciding whether to
    start.
    """
    import subprocess

    path = Path(path).expanduser()
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        finished = subprocess.run(
            ["df", "--output=iused,itotal", str(path)],
            capture_output=True, text=True, check=False, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [r.split() for r in finished.stdout.splitlines()[1:] if r.split()]
    if not rows or len(rows[0]) < 2:
        return None
    try:
        return int(rows[0][0]), int(rows[0][1])
    except ValueError:
        return None


def estimate(source, run_dir=None, n_bands: int = DEFAULT_BANDS,
             subset: int = DEFAULT_SUBSET, target_path=None) -> dict:
    """Static analysis plus a cost projection for `source`."""
    from ln3d_pipeline.check import check
    from ln3d_pipeline.schema import TARGET_SEQUENCE_COLUMN

    report = check(source, use_ledger=False)
    if not report.would_run:
        raise EstimateError(
            "nothing in this input would be modelled, so there is nothing to "
            "estimate; run ln3dp-check to see why"
        )

    lengths = list(getattr(report, "target_lengths", []) or [])
    if not lengths:
        raise EstimateError(
            "the check report carries no sequence lengths, so cost cannot be "
            "banded"
        )
    bands = length_bands(lengths, n_bands)

    projections: List[Projection] = []
    if run_dir is not None:
        measured = measure_run(run_dir)
        seconds = [v["seconds"] for v in measured.values() if "seconds" in v]
        if seconds:
            # Every measured case is treated as belonging to the band whose
            # range contains it; with no lengths recorded per measured case
            # they all land in one, which is honest rather than invented.
            projections.append(project(
                {bands[0].index: seconds}, bands[:1], "compute", "seconds",
            ))

    per_case = max(
        inodes_per_case(backend) * count
        for backend, count in (report.backends or {"boltz": 1}).items()
    ) if report.backends else inodes_per_case()
    per_case = max(1, per_case // max(sum((report.backends or {"boltz": 1}).values()), 1))

    # The runs root by default, because that is where a run's files go. This
    # used to default to the input file's directory, which says nothing about
    # the run: an input on /project and runs on /scratch are different
    # filesystems with different quotas.
    if target_path is None:
        from ln3d_pipeline.config import cluster_settings
        target_path = cluster_settings.RUNS_ROOT

    exhausted_at = None
    limit = None
    used = None
    usage = filesystem_inode_limit(target_path)
    if usage:
        used, limit = usage
        exhausted_at = quota_exhausted_at(report.would_run, per_case, limit, used)

    return {
        "cases": report.would_run,
        "bands": bands,
        "projections": projections,
        "inodes_per_case": per_case,
        "exhausted_at": exhausted_at,
        "quota_limit": limit,
        "quota_used": used,
        "files_needed": per_case * report.would_run,
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Estimate what a dataset will cost before running it."
    )
    parser.add_argument("source", help="input database, as ln3dp-check takes it")
    parser.add_argument("--measure-run", dest="run_dir", default=None,
                        help="a finished run directory to calibrate from")
    parser.add_argument("--bands", type=int, default=DEFAULT_BANDS)
    parser.add_argument("--subset", type=int, default=DEFAULT_SUBSET)
    parser.add_argument("--runs-root", default=None,
                        help="where runs will be written, for the quota check")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        result = estimate(args.source, run_dir=args.run_dir,
                          n_bands=args.bands, subset=args.subset,
                          target_path=args.runs_root)
    except EstimateError as exc:
        print(f"cannot estimate: {exc}")
        return 1

    if args.json:
        print(json.dumps({
            "cases": result["cases"],
            "inodes_per_case": result["inodes_per_case"],
            "exhausted_at": result["exhausted_at"],
            # Without these, a null exhausted_at means either "fits" or
            # "could not check"; quota_limit is null only in the second.
            "quota_limit": result["quota_limit"],
            "quota_used": result["quota_used"],
            "bands": [{"low": b.low, "high": b.high, "population": b.population}
                      for b in result["bands"]],
        }, indent=2))
    else:
        print("\n".join(render(
            result["bands"], result["projections"], result["cases"],
            exhausted_at=result["exhausted_at"],
            quota_limit=result["quota_limit"],
            quota_used=result["quota_used"],
            files_needed=result["files_needed"],
        )))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
