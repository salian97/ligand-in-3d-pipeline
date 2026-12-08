"""
AlphaFold2's farm work: prepare inputs in our environment, predict in its own.

One file with two subcommands, run by **two different interpreters**, which is
the whole reason it is shaped this way:

    python3            af2_runner.py prepare --yaml case.yaml --work-dir ...
    $AF2_VENV/bin/python af2_runner.py predict --case-json ... --params ...

`prepare` turns a Boltz YAML into AlphaFold2's inputs -- a sequence per chain
and an a3m per chain -- using the alignments this pipeline already computed.
`predict` loads AlphaFold2 and folds them. They cannot share an interpreter
(see the AlphaFold2 connector's header), but they *must* share the alignment
conversion, because a conversion that differs between the two halves is a
silent corruption rather than an error.

So: **nothing in this module imports `ln3d_pipeline` at module level**, and
nothing imports `alphafold` until `predict` actually runs. That lets the file
be executed by absolute path under either interpreter, which is how
`consolidate_case_result.py` already solves the same problem -- a farm job
runs with whatever environment `job_script.sh` set up and has no reason to
carry this project on PYTHONPATH, so `python3 -m ...` would fail there while
working perfectly in every manual test from the project directory.

`ln3d_pipeline.connectors.alphafold` imports the conversion helpers from here
rather than the other way round, so there is exactly one implementation.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

# Take this file's own directory off sys.path before anything imports
# `alphafold`.
#
# Python puts the script's directory first when a file is run by path, and
# this file's neighbour is `alphafold.py` -- *our* connector module. So
# `import alphafold` inside this process resolves to the connector, which
# imports `ln3d_pipeline`, which the AlphaFold2 virtualenv does not have.
# The failure is one line long and names neither file: `No module named
# 'ln3d_pipeline'`, raised from what looks like an AlphaFold2 import.
#
# Found by a real farm job rather than by reading, which is the argument for
# keeping it here rather than renaming the connector: the shadowing is a
# property of running a script from a package directory, so the next file
# added beside a same-named dependency would reintroduce it silently.
_OWN_DIRECTORY = str(Path(__file__).resolve().parent)
if __name__ == "__main__":
    sys.path[:] = [entry for entry in sys.path
                   if entry not in ("", ".", _OWN_DIRECTORY)]

#: Gap characters an aligned sequence may carry. The query never does: it is
#: the sequence everything else is aligned *to*.
GAP_CHARACTERS = "-."

#: Rows carrying this key were not paired to anything by ColabFold.
UNPAIRED_KEY = "-1"

#: Base-36 digits, so a pairing key fits the <=5 alphanumeric characters
#: AlphaFold2's species-identifier regex allows. 36**5 - 1 keys is far beyond
#: any alignment depth ColabFold produces, but the limit is checked rather
#: than assumed -- silently truncating a key would merge two organisms into
#: one and pair the wrong rows, which no log would ever show.
BASE36_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_PAIRING_KEY = 36 ** 5 - 1


class UnsupportedByAlphaFold(Exception):
    """Raised for a case AlphaFold2 cannot model, with the reason."""


# --------------------------------------------------------------------------
# Alignment conversion. Shared by both halves; see the module header.
# --------------------------------------------------------------------------


def _base36(number: int) -> str:
    if number == 0:
        return "0"
    digits = ""
    while number:
        number, remainder = divmod(number, 36)
        digits = BASE36_DIGITS[remainder] + digits
    return digits


def pairing_description(index: int, key: str) -> str:
    """A UniProt-shaped description whose species id encodes a pairing key.

    This is the hinge of the whole multimer path, and it is worth stating
    plainly because it looks like a trick and is not one.

    AlphaFold2-multimer pairs chains itself: `msa_pairing.pair_sequences`
    groups rows by species, pairing row *i* of chain A with row *i* of chain B
    when both come from the same organism. It reads that species out of the
    alignment's **descriptions**, via a regex that only accepts UniProt's
    `db|accession|name_SPECIES` form.

    Our cached alignments have no such descriptions -- ColabFold gives each
    row a numeric pairing key instead, which is a dense 0..N-1 index assigned
    across the paired block (`-1` meaning "pairs with nothing"), *not* an NCBI
    taxon id, despite looking like one.

    But the two encode the same fact: rows that share a key are the same
    organism's homologue in each chain. So rendering the key as a species
    identifier hands AlphaFold2 exactly the information it is looking for, in
    the form it expects, and its own tested pairing code reproduces ColabFold's
    pairing exactly. Each key appears at most once per chain, so each synthetic
    "species" holds one row per chain and the similarity tie-break inside
    `_match_rows_by_sequence_similarity` has nothing to choose between.

    The alternative was to pair the rows ourselves and hand over a pre-paired
    alignment. That puts our code where AlphaFold2's tested code could be, in
    the one place where a mistake produces a confident wrong answer rather
    than a crash.

    An unpaired row gets a description with no species id at all, which
    `pair_sequences` drops from pairing (it removes the empty species) and
    leaves in the chain's own alignment -- exactly the intended handling.
    """
    if key == UNPAIRED_KEY or not key:
        return f"ln3dp{index}"
    try:
        number = int(key)
    except ValueError:
        return f"ln3dp{index}"
    if number < 0:
        return f"ln3dp{index}"
    if number > MAX_PAIRING_KEY:
        raise UnsupportedByAlphaFold(
            f"pairing key {number} exceeds {MAX_PAIRING_KEY}, which is the "
            f"largest value that fits AlphaFold2's 5-character species "
            f"identifier. Truncating it would silently pair the wrong rows."
        )
    # tr|<6-10 alnum>|<alnum>_<species>, the form msa_identifiers accepts.
    return f"tr|LN3DP{index:05d}|L{index}_{_base36(number)}"


def read_msa_csv(csv_path):
    """[(pairing key, sequence)] from one cached alignment, query first."""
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


def msa_csv_to_a3m(csv_path, a3m_path, query_name: str = "query",
                   pairing_headers: bool = False) -> int:
    """Convert one cached MSA from Boltz's CSV to a3m. Returns rows written.

    Lossless, and deliberately so: the sequences are copied byte for byte,
    lowercase included, because that casing *is* the insertion record
    AlphaFold2 reads to build its deletion matrix. Flattening it would produce
    a valid a3m that AlphaFold2 folds slightly worse, with nothing in any log.

    **The query is the first row.** That had to be established by reading real
    cache files rather than assumed: the `key` column is not a row index but
    ColabFold's pairing key, and a monomer alignment carries `-1` on every
    single row, so treating any particular key as the query would have failed
    on exactly the ordinary case.

    AlphaFold2 folds whichever sequence comes first in an a3m, so getting this
    wrong does not raise -- it returns a confident structure of a homologue.
    The first row is therefore checked for gap characters, which a query
    cannot contain, since it is what everything else is aligned to.

    With `pairing_headers`, each row's description encodes its pairing key as
    a species identifier so AlphaFold2-multimer can pair the chains -- see
    `pairing_description`. Harmless for a monomer, which ignores descriptions
    entirely, but written only when asked so a single-chain a3m stays readable.
    """
    rows = read_msa_csv(csv_path)
    query_key, query = rows[0]
    aligned = rows[1:]

    gaps = [character for character in GAP_CHARACTERS if character in query]
    if gaps:
        raise UnsupportedByAlphaFold(
            f"the first sequence in {csv_path} contains gap characters "
            f"({''.join(gaps)}), so it is an aligned homologue rather than the "
            f"query. AlphaFold2 folds the first sequence of an a3m, so this file "
            f"would produce a structure of the wrong protein."
        )

    check_alignment_widths(rows, str(csv_path))

    Path(a3m_path).parent.mkdir(parents=True, exist_ok=True)
    with open(a3m_path, "w") as handle:
        handle.write(f">{query_name} key={query_key}\n{query}\n")
        for index, (key, sequence) in enumerate(aligned, start=1):
            if pairing_headers:
                description = pairing_description(index, key)
            else:
                # The key is carried even when it is not encoded, so the
                # conversion stays reversible and a reader can see why a row
                # did or did not pair.
                description = f"seq{index} key={key}"
            handle.write(f">{description}\n{sequence}\n")
    return len(rows)


def a3m_is_lossless(csv_path, a3m_path) -> bool:
    """Whether every sequence survived the conversion unchanged, case included.

    Exists because the failure this guards against is silent: flattened case
    produces a valid a3m that AlphaFold2 reads happily and folds slightly
    worse, with nothing in any log to say so.
    """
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


# --------------------------------------------------------------------------
# prepare: Boltz YAML -> AlphaFold2 inputs. Runs in THIS pipeline's venv.
# --------------------------------------------------------------------------


def prepare_case(yaml_path, work_dir, pairing_headers=None) -> dict:
    """Turn one Boltz YAML into AlphaFold2 inputs. Returns the case record.

    Raises UnsupportedByAlphaFold for anything AlphaFold2 cannot model, which
    the caller maps to a permanent-fail reason code: retrying a case whose
    ligand is a small molecule will not make AlphaFold2 grow a ligand pathway.
    """
    import yaml  # not at module level: `predict` runs where this may be absent

    yaml_path = Path(yaml_path)
    stem = yaml_path.stem
    with open(yaml_path) as handle:
        document = yaml.safe_load(handle) or {}

    chains = []
    for entry in document.get("sequences") or []:
        if not isinstance(entry, dict) or not entry:
            continue
        kind, body = next(iter(entry.items()))
        if kind != "protein":
            raise UnsupportedByAlphaFold(
                f"{stem} contains a {kind!r} entity. AlphaFold2 models proteins "
                f"only -- there is no ligand or nucleic-acid pathway in it at "
                f"all, so this case belongs to Boltz-2."
            )
        sequence = (body or {}).get("sequence")
        if not sequence:
            raise UnsupportedByAlphaFold(f"{stem} has a protein chain with no sequence")
        chains.append({"id": str((body or {}).get("id") or chr(65 + len(chains))),
                       "sequence": sequence,
                       "msa_csv": (body or {}).get("msa") or ""})

    if not chains:
        raise UnsupportedByAlphaFold(f"{stem} has no protein chains")

    # Pairing headers matter only for a multimer, and writing them for a
    # monomer would put a synthetic UniProt accession in a file where a reader
    # might take it for a real one.
    if pairing_headers is None:
        pairing_headers = len(chains) > 1

    case_dir = Path(work_dir) / stem
    case_dir.mkdir(parents=True, exist_ok=True)

    for chain in chains:
        if not chain["msa_csv"]:
            raise UnsupportedByAlphaFold(
                f"{stem} chain {chain['id']} has no precomputed MSA. Run the "
                f"MSA precompute stage first, or use --msa-mode native."
            )
        if not Path(chain["msa_csv"]).is_file():
            raise UnsupportedByAlphaFold(
                f"{stem} chain {chain['id']} references a missing MSA: "
                f"{chain['msa_csv']}"
            )
        a3m_path = case_dir / f"{chain['id']}.a3m"
        chain["rows"] = msa_csv_to_a3m(
            chain["msa_csv"], a3m_path,
            query_name=f"{stem}_{chain['id']}",
            pairing_headers=pairing_headers,
        )
        chain["a3m"] = str(a3m_path)

    record = {
        "stem": stem,
        "yaml": str(yaml_path),
        "multimer": len(chains) > 1,
        "paired": bool(pairing_headers),
        "chains": chains,
    }
    case_json = case_dir / "case.json"
    case_json.write_text(json.dumps(record, indent=2) + "\n")
    record["case_json"] = str(case_json)
    return record


# --------------------------------------------------------------------------
# predict: AlphaFold2 itself. Runs in AlphaFold2's OWN venv.
# --------------------------------------------------------------------------


def _install_compatibility_shims() -> None:
    """Restore two names AlphaFold2 2.3 uses that its dependencies renamed.

    Both are aliases for things that still exist under another name, which is
    what makes patching them safe rather than a fork. Neither is optional:
    without them `alphafold.data` does not import at all.

    * biopython 1.80 removed `Bio.Data.SCOPData`. Its single use in AlphaFold2
      is one 3-letter-to-1-letter residue dictionary in `mmcif_parsing.py`,
      and the same mapping lives in `Bio.Data.PDBData`. No biopython below
      1.80 has a Python 3.11 build, so aliasing is the only route.
    * numpy 2.0 removed `np.string_`, which in numpy 1.x *was* `np.bytes_` --
      the same object under two names. This only matters if a numpy 2 somehow
      reaches this venv; the pinned install uses 1.26, where the name exists
      and this is a no-op. It is here because the failure it prevents is an
      AttributeError thrown from inside AlphaFold2's multimer pairing, hours
      into a farm, naming nothing a reader could act on.
    """
    import types

    import numpy as np

    if not hasattr(np, "string_"):
        np.string_ = np.bytes_

    if "Bio.Data.SCOPData" not in sys.modules:
        try:
            from Bio.Data import SCOPData  # noqa: F401
        except ImportError:
            try:
                from Bio.Data import PDBData
            except ImportError:
                # No biopython at all. Not this function's problem to report:
                # AlphaFold2's own import will say so, and more clearly than
                # a shim complaining about a module it was only patching.
                return

            shim = types.ModuleType("Bio.Data.SCOPData")
            shim.protein_letters_3to1 = PDBData.protein_letters_3to1_extended
            sys.modules["Bio.Data.SCOPData"] = shim


def _chain_features(sequence, description, a3m_text):
    """Monomer features for one chain, from its sequence and alignment."""
    from alphafold.data import parsers, pipeline

    msa = parsers.parse_a3m(a3m_text)
    features = pipeline.make_sequence_features(
        sequence=sequence, description=description, num_res=len(sequence)
    )
    features.update(pipeline.make_msa_features([msa]))
    return features, msa


def build_features(record, random_seed: int = 0):
    """The feature dict AlphaFold2 folds, for a monomer or a multimer.

    The multimer branch is deliberately thin: it assembles per-chain features
    and then hands them to AlphaFold2's own `pair_and_merge`, which does the
    pairing, the cropping and the merging. Our only contribution is encoding
    the pairing keys where that code looks for them -- see
    `pairing_description`.
    """
    from alphafold.data import feature_processing, pipeline_multimer
    from alphafold.data import msa_pairing, pipeline

    chains = record["chains"]
    if len(chains) == 1:
        chain = chains[0]
        features, _ = _chain_features(
            chain["sequence"], record["stem"], Path(chain["a3m"]).read_text()
        )
        return features

    all_chain_features = {}
    for chain in chains:
        a3m_text = Path(chain["a3m"]).read_text()
        features, msa = _chain_features(chain["sequence"], chain["id"], a3m_text)
        # The same alignment serves twice: as this chain's own MSA, and as the
        # pool of pairing candidates. AlphaFold2 keeps them apart by the
        # `_all_seq` suffix, pairs within the pool, and leaves whatever did
        # not pair in the chain's own MSA.
        paired_pool = pipeline.make_msa_features([msa])
        features.update({
            f"{name}_all_seq": value
            for name, value in paired_pool.items()
            if name in msa_pairing.MSA_FEATURES + ("msa_species_identifiers",)
        })
        all_chain_features[chain["id"]] = pipeline_multimer.convert_monomer_features(
            features, chain["id"]
        )

    merged = feature_processing.pair_and_merge(
        pipeline_multimer.add_assembly_features(all_chain_features)
    )
    return pipeline_multimer.pad_msa(merged, 512)


def model_config_for(model_name, multimer, recycles=3):
    """AlphaFold2's config for one case, with templates switched off.

    **Both halves of "off" are required, and only one of them is obvious.**
    `data.common.use_templates` governs the *feature pipeline* -- whether
    template features are built. `model.embeddings_and_evoformer.template.
    enabled` governs the *network* -- whether it asks for them. Set only the
    first, as an earlier version did, and the model reaches for features that
    were never made and dies with a bare `KeyError: 'template_mask'` from
    inside the evoformer, naming neither the config nor the case. The
    multimer config has no `data` section at all, so there the model switch is
    the only one there is.

    No template search is run by this pipeline, so there are genuinely no
    templates. The alternative -- synthesising empty template features and
    leaving the branch on, which is what ColabFold does -- computes a branch
    whose inputs are all zero. Turning it off states the same thing without
    the pretence.
    """
    from alphafold.model import config

    cfg = config.model_config(model_name)
    cfg.model.embeddings_and_evoformer.template.enabled = False
    cfg.model.num_recycle = recycles
    if multimer:
        cfg.model.num_ensemble_eval = 1
    else:
        cfg.data.common.use_templates = False
        cfg.data.common.num_recycle = recycles
        cfg.data.eval.num_ensemble = 1
    return cfg


def unpack_prediction(returned):
    """`(result, recycles_used)` from whatever `RunModel.predict` returned.

    The two AlphaFold2 distributions disagree here, and silently. DeepMind's
    `predict` returns the result dict; ColabFold's returns
    `(result, r)` -- the dict plus the recycle index it stopped at, because
    that build does early stopping on `recycle_early_stop_tolerance`. Indexing
    the tuple as a dict fails with `TypeError: tuple indices must be integers
    or slices, not str`, which names neither distribution and arrives only
    after a full fold has been paid for.

    Accepting both keeps this runner working against either, and the recycle
    count is worth having rather than discarding: with early stopping, "3
    recycles requested" and "3 recycles used" are different facts.

    `r` counts recycles actually completed, so it is reported as-is. A first
    version added one, reasoning that `r` was a zero-based index. The smoke
    test disproved that: a run asking for 3 recycles returned `r == 3`, which
    the +1 turned into "4 used against 3 requested" -- a results column that
    reads as a bug in its own right.
    """
    if isinstance(returned, tuple):
        result, used = returned[0], returned[1] if len(returned) > 1 else None
        return result, (None if used is None else int(used))
    return returned, None


def run_alphafold(record, params_dir, out_dir, model_name="", seed=0, recycles=3):
    """Fold one prepared case. Returns {metric: value} for the results row."""
    import numpy as np
    from alphafold.common import protein, residue_constants
    from alphafold.model import data, model

    multimer = bool(record["multimer"])
    if not model_name:
        model_name = "model_1_multimer_v3" if multimer else "model_1_ptm"

    weights = Path(params_dir) / "params" / f"params_{model_name}.npz"
    if not weights.is_file():
        raise FileNotFoundError(
            f"no AlphaFold2 parameters at {weights}. Download them on a login "
            f"node: compute nodes have no internet."
        )

    cfg = model_config_for(model_name, multimer=multimer, recycles=recycles)

    features = build_features(record, random_seed=seed)
    runner = model.RunModel(cfg, data.get_model_haiku_params(model_name, str(params_dir)))
    processed = runner.process_features(features, random_seed=seed)
    prediction, used_recycles = unpack_prediction(
        runner.predict(processed, random_seed=seed)
    )

    plddt = np.asarray(prediction["plddt"], dtype=np.float32)
    b_factors = np.repeat(plddt[:, None], residue_constants.atom_type_num, axis=-1)
    structure = protein.from_prediction(
        features=processed,
        result=prediction,
        b_factors=b_factors,
        remove_leading_feature_dimension=not multimer,
    )

    case_out = Path(out_dir) / record["stem"]
    case_out.mkdir(parents=True, exist_ok=True)
    pdb_path = case_out / "ranked_0.pdb"
    pdb_path.write_text(protein.to_pdb(structure))

    metrics = {
        "case": record["stem"],
        "cif_path": str(pdb_path),
        "af2_model": model_name,
        "af2_recycles": recycles,
        "af2_recycles_used": "" if used_recycles is None else used_recycles,
        "plddt": round(float(plddt.mean()), 4),
        "ptm": round(float(prediction["ptm"]), 4) if "ptm" in prediction else "",
        "iptm": round(float(prediction["iptm"]), 4) if "iptm" in prediction else "",
        "ranking_confidence": round(float(prediction.get("ranking_confidence", 0.0)), 4),
        "n_chains": len(record["chains"]),
    }
    (case_out / "confidence.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def append_results_row(results_csv, row) -> None:
    """Append one row, writing the header only when creating the file."""
    results_csv = Path(results_csv)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = results_csv.is_file() and results_csv.stat().st_size > 0
    with open(results_csv, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _fail(reason: str, message: str) -> int:
    """Report a failure the way the farm runner reads it.

    `REASON=<CODE>` on stdout, because the shell captures this script's output
    and greps one line out of it. The code must be a key in
    `retry_policy.REASON_DECISIONS`, which raises on an unmapped code so a new
    failure mode cannot quietly become "retry forever".
    """
    print(f"REASON={reason}")
    print(message, file=sys.stderr)
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Boltz YAML -> AlphaFold2 inputs")
    prepare.add_argument("--yaml", required=True)
    prepare.add_argument("--work-dir", required=True)

    predict = sub.add_parser("predict", help="fold prepared inputs")
    predict.add_argument("--case-json", required=True)
    predict.add_argument("--params", required=True)
    predict.add_argument("--out-dir", required=True)
    predict.add_argument("--results-csv", default="")
    predict.add_argument("--model", default="")
    predict.add_argument("--seed", type=int, default=0)
    predict.add_argument("--recycles", type=int, default=3)

    args = parser.parse_args(argv)

    if args.command == "prepare":
        try:
            record = prepare_case(args.yaml, args.work_dir)
        except UnsupportedByAlphaFold as exc:
            return _fail("UNSUPPORTED_CASE", str(exc))
        except FileNotFoundError as exc:
            return _fail("NO_MSA", str(exc))
        print(record["case_json"])
        return 0

    record = json.loads(Path(args.case_json).read_text())
    try:
        _install_compatibility_shims()
    except ImportError as exc:
        return _fail("AF2_IMPORT_FAILURE", f"compatibility shims failed: {exc}")
    try:
        metrics = run_alphafold(
            record, args.params, args.out_dir,
            model_name=args.model, seed=args.seed, recycles=args.recycles,
        )
    except FileNotFoundError as exc:
        return _fail("MISSING_PARAMS", str(exc))
    except ImportError as exc:
        return _fail("AF2_IMPORT_FAILURE", str(exc))
    except UnsupportedByAlphaFold as exc:
        return _fail("UNSUPPORTED_CASE", str(exc))
    except MemoryError as exc:
        return _fail("OOM", str(exc))
    except Exception as exc:  # noqa: BLE001 - the farm needs a reason, not a traceback
        message = str(exc)
        if "out of memory" in message.lower() or "RESOURCE_EXHAUSTED" in message:
            return _fail("OOM", message)
        import traceback

        traceback.print_exc()
        return _fail("EXCEPTION", message)

    if args.results_csv:
        append_results_row(args.results_csv, metrics)
    print(f"RESULT={json.dumps(metrics)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
