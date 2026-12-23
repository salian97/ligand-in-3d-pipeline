"""
Stage D driver: merge every round's farm results into one consolidated CSV
plus an organized .cif directory, cross-referenced against filtering,
MSA-precompute, and retry-round outcomes into a single scriptable QA report.

Invoked by slurm/stage_d_consolidate.sh as:
    python -m ln3d_pipeline.consolidate_and_qa --run-dir <RUN_DIR>

Replaces consolidate_boltz_results.py / extract_predictions.py /
unzipAndConsolidateResults.sh / generateRunLog.py from the old
03-06-2026-boltz2-run with one script, producing a CSV (not Excel) QA
report — this project's last stage before Stage E's (dry-run, for now)
upload.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path
from typing import Dict

from ln3d_pipeline.framework.combine_results import combine_results

from ln3d_pipeline import aggregate
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors import farm_directories
from ln3d_pipeline import orchestration_state as state_mod
from ln3d_pipeline.run_ledger import TERMINAL_STATUSES, RunLedger
from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    TARGET_ID_COLUMN,
    pairs_in_subdir,
    parse_case_stem,
)

QA_FIELDNAMES = [LIGAND_ID_COLUMN, TARGET_ID_COLUMN, "status", "reason", "round"]


def _is_better(candidate: dict, current: dict) -> bool:
    candidate_has_affinity = candidate.get("affinity_pred_value", "") not in ("", None)
    current_has_affinity = current.get("affinity_pred_value", "") not in ("", None)
    if candidate_has_affinity != current_has_affinity:
        return candidate_has_affinity
    return True


def merge_across_farms(run_dir: Path) -> Dict[str, dict]:
    """Combine every round's farm(s) RESULTS into one {case: row} dict,
    reusing ln3d_pipeline.framework.combine_results per farm, then applying the
    same prefer-non-blank-affinity dedup rule across farms/rounds (a case
    can legitimately appear in more than one round if its first attempt
    only got as far as a stub/partial result before failing)."""
    best_by_case: Dict[str, dict] = {}
    for farm_dir in farm_directories(run_dir):
        combined_path = farm_dir / "RESULTS" / "combined_results.csv"
        combine_results(farm_dir, combined_path)
        if not combined_path.exists():
            continue
        with open(combined_path, newline="") as f:
            for row in csv.DictReader(f):
                case = row["case"]
                if case in best_by_case and not _is_better(row, best_by_case[case]):
                    continue
                best_by_case[case] = row
    return best_by_case


def results_by_pair(best_by_case: Dict[str, dict]) -> Dict[str, dict]:
    """Re-key combined results from case (YAML stem) to pair_key(DrugBank ID,
    UniProt ID), dropping any case whose filename doesn't match the expected
    naming convention -- printed as a warning rather than lost silently,
    since a case reaching this point already has a real, successful boltz
    result sitting in it; a naming mismatch here would otherwise make a
    genuine success vanish from the final report with no indication why."""
    by_pair = {}
    for case, row in best_by_case.items():
        case_id = parse_case_stem(case)
        if case_id is None:
            print(
                f"WARNING: case {case!r} has a result but its name doesn't match the "
                f"expected <n>_<DrugBankID>_<UniProtID>[_P] convention -- excluded from "
                f"final_results.csv/qa_report.csv. Check the YAML naming/schema.",
                file=sys.stderr,
            )
            continue
        by_pair[case_id.pair] = row
    return by_pair


#: Structure formats a backend may produce. Boltz-2 writes mmCIF; HADDOCK3
#: writes PDB. Anything else is copied through unchanged rather than refused,
#: because a backend added later should not need this list edited.
STRUCTURE_SUFFIXES = (".cif", ".pdb")


def copy_structures(by_pair: Dict[tuple, dict], consolidated_dir: Path) -> Dict[tuple, str]:
    """Collect each pair's predicted structure under
    consolidated/structures/<LigandID>_<TargetID><ext>, keeping the source
    extension.

    The extension is preserved rather than normalised because the formats are
    not interchangeable: Boltz-2 emits mmCIF, HADDOCK3 emits PDB, and
    rewriting one as the other would mean a conversion step that can lose
    information for no gain. Downstream readers already handle both -- DockQ
    parses mmCIF natively, and Biopython picks a parser by suffix.

    The directory is `structures/`, not `cif/`: the old name stopped being
    true the moment a second backend existed. Nothing reads it by path --
    consumers take the location from final_results.csv -- so renaming it
    costs nothing.

    Returns {pair: dest_path} for pairs actually collected. A pair with no
    result row, or whose source file has gone, is simply absent rather than
    raising: Stage D must finish and report even when some cases are
    incomplete.
    """
    structure_dir = consolidated_dir / "structures"
    structure_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for pair, row in by_pair.items():
        src = row.get("cif_path")
        if not src or not Path(src).is_file():
            continue
        suffix = Path(src).suffix.lower() or ".cif"
        ligand_id, target_id = pair
        dest = structure_dir / f"{ligand_id}_{target_id}{suffix}"
        shutil.copyfile(src, dest)
        copied[pair] = str(dest)
    return copied


#: The name this had while Boltz-2 was the only backend. Kept so an external
#: script or notebook written against it keeps working.
copy_cifs = copy_structures


#: Per-metajob containers, named like the results CSVs beside them.
_CONTAINER_GLOBS = (
    (aggregate.SQLITE, "structures.*.sqlite"),
    (aggregate.ZIP, "structures.*.zip"),
)


def find_farm_containers(run_dir: Path):
    """`(format, [paths])` for the per-metajob containers a run produced.

    Format is discovered from what is on disk rather than read from the
    config, because Stage D may well be run by someone who was not there
    when the run was submitted -- and because a config that has since been
    edited would otherwise make a finished run unreadable.
    """
    for kind, pattern in _CONTAINER_GLOBS:
        found = sorted(
            path
            for farm_dir in farm_directories(run_dir)
            for path in (farm_dir / "RESULTS").glob(pattern)
        )
        if found:
            return kind, found
    return aggregate.FILES, []


def merge_structures(run_dir: Path, by_pair: Dict[tuple, dict], consolidated_dir: Path) -> Dict[tuple, str]:
    """Combine the farm's per-metajob containers into one, and return each
    pair's locator into it.

    The same step `combine_results` performs for the per-metajob CSVs, in
    the same place and for the same reason: many writers during the run, one
    artefact after it.

    Returns {} when the run did not aggregate, which is how `run` decides
    between this and copying loose files. That test is on the artefacts
    rather than on a flag so that a run submitted with aggregation and
    consolidated without it -- or the reverse -- still produces the right
    answer instead of an empty report.
    """
    kind, parts = find_farm_containers(run_dir)
    if not parts:
        return {}

    destination = consolidated_dir / f"structures.{kind}"
    consolidated_dir.mkdir(parents=True, exist_ok=True)
    aggregate.merge(kind, parts, destination)

    located = {}
    with aggregate.open_aggregator(kind, destination) as store:
        for pair in by_pair:
            # `contains` rather than trusting the row: a case whose metajob
            # died between committing the structure and writing the CSV row
            # is in the container but not in by_pair, and one whose row
            # survived a container that did not is the reverse. Only the
            # intersection is a structure anything can actually open.
            if store.contains(pair):
                located[pair] = aggregate.locator(kind, destination, pair)
    return located


def write_final_results(
    run_dir: Path,
    by_pair: Dict[tuple, dict],
    cif_paths: Dict[tuple, str],
    out_path: Path,
) -> None:
    """Left-join the input CSV (every DrugBank metadata column) onto the
    per-pair result rows, extending it with Boltz's own result columns --
    matching/extending the serag_errors_no_period.csv schema from the old
    workflow."""
    input_csv = run_dir / "input.csv"
    with open(input_csv, newline="") as f:
        input_rows = list(csv.DictReader(f))
        input_fieldnames = list(input_rows[0].keys()) if input_rows else []

    result_fieldnames = set()
    for row in by_pair.values():
        result_fieldnames.update(row.keys())
    result_fieldnames.discard("case")
    result_fieldnames.discard("cif_path")
    # Written explicitly below from the structure actually collected, so
    # leaving it here too would emit the column twice.
    result_fieldnames.discard("structure_format")
    result_fieldnames = sorted(result_fieldnames)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        # `cif_path` keeps its name despite now holding PDBs too: it is also a
        # column of state/run_ledger.csv, which carries 18,932 rows of history
        # from the original DrugBank run. `structure_format` carries the
        # distinction instead, which is additive and breaks nothing.
        writer = csv.DictWriter(
            f,
            fieldnames=input_fieldnames + ["cif_path", "structure_format"] + result_fieldnames,
        )
        writer.writeheader()
        for row in input_rows:
            pair = (row[LIGAND_ID_COLUMN], row[TARGET_ID_COLUMN])
            result_row = by_pair.get(pair, {})
            out_row = dict(row)
            structure = cif_paths.get(pair, "")
            out_row["cif_path"] = structure
            # The per-case row knows the format first-hand; the suffix is a
            # fallback for rows written before that column existed, and the
            # only thing available for a locator, which has no suffix at all.
            out_row["structure_format"] = (
                result_row.get("structure_format")
                or (Path(structure).suffix.lstrip(".") if structure else "")
            )
            for field in result_fieldnames:
                out_row[field] = result_row.get(field, "")
            writer.writerow(out_row)


def _read_filtered_out(run_dir: Path) -> Dict[tuple, dict]:
    path = run_dir / "filtered_out.csv"
    entries = {}
    if not path.exists():
        return entries
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pair = (row[LIGAND_ID_COLUMN], row[TARGET_ID_COLUMN])
            entries[pair] = {"status": "FILTERED_OUT", "reason": row["reason"], "round": ""}
    return entries


def _read_msa_excluded(run_dir: Path) -> Dict[tuple, dict]:
    path = run_dir / "msa_excluded_subdirs.csv"
    entries = {}
    if not path.exists():
        return entries
    yaml_root = run_dir / "yamls"
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for case_id in pairs_in_subdir(yaml_root, row["subdir_code"]):
                entries[case_id.pair] = {
                    "status": "FAILED_MSA_PRECOMPUTE",
                    "reason": "MSA precompute failed for this protein",
                    "round": "",
                }
    return entries


def _read_skipped_cases(run_dir: Path) -> Dict[tuple, str]:
    """
    Pairs whose individual case produced nothing usable, from every farm's
    RESULTS/skipped.*.log.

    These are invisible to Stage C, which classifies a whole batch from its
    exit status: boltz catches a per-sample CUDA out-of-memory itself and
    skips that one case, and silently skips an input it cannot embed (an
    unparseable ligand, say), then exits 0 for the batch as a whole. The
    batch is recorded OK and never retried, so without reading these logs
    the pair just vanishes into "no terminal status recorded anywhere" at
    the end of the run.

    A stem appearing here is not necessarily a failure: single_case.sh also
    logs a case whose structure finished before its affinity pass did, and a
    later round may well consolidate it. Callers must therefore treat this
    as a fallback, consulted only for pairs with no result of their own.
    """
    skipped: Dict[tuple, str] = {}
    for farm_dir in farm_directories(run_dir):
        for log_path in sorted((farm_dir / "RESULTS").glob("skipped.*.log")):
            for line in log_path.read_text().splitlines():
                if not line.strip():
                    continue
                stem, _, reason = line.partition("\t")
                case_id = parse_case_stem(stem.strip())
                if case_id is None:
                    continue
                skipped[case_id.pair] = reason.strip() or "no output or parse error"
    return skipped


def write_qa_report(
    run_dir: Path,
    by_pair: Dict[tuple, dict],
    cif_paths: Dict[tuple, str],
    state: dict,
    out_path: Path,
) -> None:
    """
    One row per input pair: status in {SUCCESS, PERMANENT_FAIL_BAD_INPUT,
    PERMANENT_FAIL_OOM, PERMANENT_FAIL_OTHER, PERMANENT_FAIL_MAX_ROUNDS,
    FILTERED_OUT, FAILED_MSA_PRECOMPUTE, FAILED_PREDICTION}.
    """
    input_csv = run_dir / "input.csv"
    with open(input_csv, newline="") as f:
        input_rows = list(csv.DictReader(f))

    filtered = _read_filtered_out(run_dir)
    msa_excluded = _read_msa_excluded(run_dir)
    skipped = _read_skipped_cases(run_dir)
    permanent_fails = {
        (e["ligand_id"], e["target_id"]): e for e in state.get("permanent_fails", [])
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QA_FIELDNAMES)
        writer.writeheader()
        for row in input_rows:
            pair = (row[LIGAND_ID_COLUMN], row[TARGET_ID_COLUMN])
            # A structure on disk is the whole test. Affinity is deliberately
            # NOT required here: Boltz predicts it only for a `ligand` chain, so
            # a protein, antibody, DNA or RNA ligand completes without one, and
            # demanding it used to send every such case to UNRESOLVED below --
            # losing real results, and with them Stage E, which uploads only
            # SUCCESS rows.
            #
            # Nothing is weakened by dropping the check, because the affinity
            # expectation is already enforced upstream where it belongs:
            # consolidate_case_result.consolidate_one refuses to write a row at
            # all while a case that *asked* for affinity is still missing it
            # (wants_affinity = record["affinity"] is not None). So a pair can
            # only reach cif_paths having satisfied whatever it asked for.
            if pair in cif_paths:
                status, reason, round_ = "SUCCESS", "", ""
            elif pair in filtered:
                status, reason, round_ = filtered[pair]["status"], filtered[pair]["reason"], filtered[pair]["round"]
            elif pair in msa_excluded:
                status, reason, round_ = msa_excluded[pair]["status"], msa_excluded[pair]["reason"], msa_excluded[pair]["round"]
            elif pair in permanent_fails:
                status, reason, round_ = permanent_fails[pair]["status"], permanent_fails[pair]["reason"], permanent_fails[pair]["round"]
            elif pair in skipped:
                # Its batch exited 0, so Stage C never saw a failure here.
                status, reason, round_ = "FAILED_PREDICTION", skipped[pair], ""
            else:
                status, reason, round_ = "UNRESOLVED", "no terminal status recorded anywhere", ""
            writer.writerow({
                LIGAND_ID_COLUMN: pair[0],
                TARGET_ID_COLUMN: pair[1],
                "status": status,
                "reason": reason,
                "round": round_,
            })


#: QA statuses that mean "this run produced no outcome for this pair", as
#: opposed to a result it is entitled to record. `FILTERED_OUT` is what a pair
#: dropped *because the ledger already settled it* comes back as, so writing
#: one of these over an existing terminal status would erase the very record
#: that caused the pair to be skipped.
NON_OUTCOME_STATUSES = {"FILTERED_OUT", "UNRESOLVED"}


def update_run_ledger(run_dir: Path, qa_report_path: Path, ledger: RunLedger, cif_paths: Dict[tuple, str]) -> None:
    """Record this run's QA report in the cross-run ledger.

    The ledger spans every run, so this must only ever *add* to what earlier
    runs established. Two guards, both about pairs this run did not attempt:

    * A pair already holding a terminal status is left alone when this run has
      no outcome for it. Stage A drops such pairs precisely *because* the
      ledger settled them, and they return as ``FILTERED_OUT``.
    * A recorded ``cif_path`` is never blanked by a run that produced no file,
      which can happen even for a status this run may legitimately write.

    Anything this run really did still overwrites freely -- a retry turning a
    previous ``PERMANENT_FAIL_OOM`` into ``SUCCESS`` is the point of retrying.
    """
    with open(qa_report_path, newline="") as f:
        for row in csv.DictReader(f):
            pair = (row[LIGAND_ID_COLUMN], row[TARGET_ID_COLUMN])
            status = row["status"]
            existing = ledger.get(*pair)

            if (
                status in NON_OUTCOME_STATUSES
                and existing
                and existing.get("status") in TERMINAL_STATUSES
            ):
                continue

            cif_path = cif_paths.get(pair, "")
            if not cif_path and existing:
                cif_path = existing.get("cif_path", "")

            ledger.set(
                *pair,
                status=status,
                reason=row["reason"],
                round=row["round"],
                cif_path=cif_path,
                run_id=run_dir.name,
            )
    ledger.save()


def run(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    state = state_mod.load(run_dir)

    best_by_case = merge_across_farms(run_dir)
    by_pair = results_by_pair(best_by_case)

    consolidated_dir = run_dir / "consolidated"
    # A run that aggregated has nothing to copy -- its structures are already
    # in the farm's containers and merging them is the whole collection step.
    # A run that did not falls through to the loose-file path unchanged.
    cif_paths = merge_structures(run_dir, by_pair, consolidated_dir)
    container = "structures container" if cif_paths else "structures directory"
    if not cif_paths:
        cif_paths = copy_cifs(by_pair, consolidated_dir)

    write_final_results(run_dir, by_pair, cif_paths, consolidated_dir / "final_results.csv")

    qa_report_path = consolidated_dir / "qa_report.csv"
    write_qa_report(run_dir, by_pair, cif_paths, state, qa_report_path)

    ledger = RunLedger(cluster_settings.RUN_LEDGER_PATH)
    update_run_ledger(run_dir, qa_report_path, ledger, cif_paths)

    print(f"Consolidated {len(cif_paths)} structures into {consolidated_dir} ({container})")
    print(f"Final results: {consolidated_dir / 'final_results.csv'}")
    print(f"QA report:     {qa_report_path}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    # argv for an executor with no scheduler, which calls this in-process.
    args = parser.parse_args(argv)
    run(args.run_dir)


if __name__ == "__main__":
    sys.exit(main())
