"""
Antibody--antigen docking: HADDOCK3, guided by ProABC-2 (paper section 2.9).

Both tools live outside this project's environment, and for different
reasons. Getting that distinction right is the whole point of this module:

* **HADDOCK3** needs numpy >= 2; Boltz-2 in the Alliance wheelhouse runs on
  numpy 1.26, and DockQ pins numpy < 2. Same Python, incompatible packages,
  so it gets its own virtualenv and is called as a subprocess.
* **ProABC-2** needs its own virtualenv too, and for the same ordinary
  reason: it caps at ``pandas<3`` while this project runs pandas 3.
  (Verified 2026-12-08.) Earlier versions of this module said a container
  was the *only* possibility because ProABC-2 pinned TensorFlow 1.14 and
  Python 3.7 and its repository had been archived. That described **v0.1.2**
  and is no longer true: **v1.0.1** requires Python ``>=3.10,<3.14``, has no
  TensorFlow dependency at all, and the repository is not archived -- it was
  last pushed to on 2026-12-05. PyPI still serves only the old 0.1.2, so
  1.0.1 installs from git.

  Its two external tools are HMMER, which is an Lmod module here
  (``hmmer/3.4``), and **IgBLAST, which is not** -- that needs a one-time
  NCBI tarball staged from a login node, and is the only real friction left.

Neither is installed by this project. `ln3dp-doctor` reports what is missing
and the exact command to fix it, which is the whole arrangement: Ln3DP
orchestrates tools, it does not vendor them.

Why ProABC-2 at all: HADDOCK3 is an *information-driven* docking method. It
wants to be told which residues form the interface, and ProABC-2 predicts
an antibody's paratope from its heavy- and light-chain sequences. Those
predictions become the ambiguous interaction restraints HADDOCK3 docks
against. Without them HADDOCK3 would be doing blind docking, which is the
thing section 2.9 says Boltz-2 is for.
"""

from pathlib import Path
from typing import Optional, Sequence

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.base import (
    Availability,
    Connector,
    ExecutionEnvironment,
    FarmResources,
    Predictor,
    apptainer_executable,
    run_in_venv,
    venv_python,
    site_remedy,
)


class RestraintsUnavailable(RuntimeError):
    """Raised when ambiguous restraints cannot be built for a case."""


def restraint_spec(paratope: Sequence[int],
                   antigen_active: Sequence[int] = (),
                   antigen_passive: Sequence[int] = (),
                   antibody_chain: str = "A",
                   antigen_chain: str = "B") -> list:
    """The input `haddock-restraints tbl` reads, as a JSON-ready list.

    **Why this builds a spec rather than an `ambig.tbl` directly.** HADDOCK3
    ships `haddock-restraints`, which turns a list of per-chain residue
    selections into its AIR format. Writing that format here instead would put
    our code in a path where a mistake is not a crash but a differently-docked
    complex. Same reasoning as the AlphaFold2 MSA pairing: describe the
    biology, let the tool's own code express it.

    `active` residues are ones HADDOCK3 drives into the interface; `passive`
    residues are allowed to be there but not required. The antibody's paratope
    is always active -- that is what ProABC-2 is for.

    **The antigen side is where the honesty is needed.** With a known epitope,
    pass it as `antigen_active` and this is the information-driven docking
    section 2.9 describes. With no epitope -- which is this pipeline's default,
    since nothing in the input carries one -- the antigen's accessible surface
    goes in as `antigen_passive`, and that is BonvinLab's "All Surface"
    scenario. It is much weaker: 7.5% top-1 against AlphaFold-type methods'
    32.5% on the same 40 complexes, which is why single-domain antibodies are
    routed to Boltz-2 instead (see `schema.antibody_format`). Stating it here
    so nobody reads an ambig.tbl as evidence that the epitope was known.
    """
    paratope = sorted({int(r) for r in paratope})
    if not paratope:
        raise RestraintsUnavailable(
            "no paratope residues, so there is nothing to drive the docking. "
            "HADDOCK3 without restraints is blind docking, which is what "
            "Boltz-2 is for."
        )
    active = sorted({int(r) for r in antigen_active})
    passive = sorted({int(r) for r in antigen_passive})
    if not active and not passive:
        raise RestraintsUnavailable(
            "the antigen has neither an epitope nor an accessible surface to "
            "restrain against; HADDOCK3 would have nothing to aim at"
        )
    return [
        {"id": 1, "chain": antibody_chain, "active": paratope,
         "passive": [], "target": [2]},
        {"id": 2, "chain": antigen_chain, "active": active,
         "passive": passive, "target": [1]},
    ]


def antibody_restraint_spec(paratope_by_chain: dict,
                            antigen_active: Sequence[int] = (),
                            antigen_passive: Sequence[int] = (),
                            antigen_chain: str = "C") -> list:
    """A restraint spec for an antibody whose paratope spans several chains.

    A paired antibody occupies two chains, so `restraint_spec`'s single
    `antibody_chain` cannot describe it -- and the antigen then cannot be
    chain B either, because B is the light chain. Each antibody chain
    becomes its own restraint block targeting the antigen, and the antigen
    targets all of them.

    Getting this wrong is not loud. Naming one antibody chain would simply
    drop the other chain's paratope, and HADDOCK3 would dock a half-restrained
    antibody without complaint.
    """
    blocks, antibody_ids = [], []
    for index, (chain, residues) in enumerate(sorted(paratope_by_chain.items()), start=1):
        residues = sorted({int(r) for r in residues})
        if not residues:
            continue
        antibody_ids.append(index)
        blocks.append({"id": index, "chain": chain, "active": residues,
                       "passive": [], "target": []})
    if not blocks:
        raise RestraintsUnavailable(
            "no paratope residues on any antibody chain, so there is nothing "
            "to drive the docking"
        )

    antigen_id = len(blocks) + 1
    active = sorted({int(r) for r in antigen_active})
    passive = sorted({int(r) for r in antigen_passive})
    if not active and not passive:
        raise RestraintsUnavailable(
            "the antigen has neither an epitope nor an accessible surface to "
            "restrain against; HADDOCK3 would have nothing to aim at"
        )
    for block in blocks:
        block["target"] = [antigen_id]
    blocks.append({"id": antigen_id, "chain": antigen_chain, "active": active,
                   "passive": passive, "target": antibody_ids})
    return blocks


def write_ambig_tbl(spec, tbl_path, venv=None) -> Path:
    """Render a restraint spec to an `ambig.tbl` with HADDOCK3's own tool.

    Runs in HADDOCK3's virtualenv through `run_in_venv`, which scrubs
    PYTHONPATH and VIRTUAL_ENV -- without that, this project's numpy 1.26
    arrives through the side door and the separate venv has bought nothing.
    """
    import json

    venv = Path(venv or cluster_settings.HADDOCK3_VENV).expanduser()
    tbl_path = Path(tbl_path)
    tbl_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path = tbl_path.with_suffix(".json")
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")

    finished = run_in_venv(venv, ["haddock-restraints", "tbl", str(spec_path)])
    if finished.returncode != 0 or not finished.stdout.strip():
        raise RestraintsUnavailable(
            f"haddock-restraints could not build restraints from {spec_path}: "
            f"{(finished.stderr or finished.stdout).strip()[-400:]}"
        )
    tbl_path.write_text(finished.stdout)
    return tbl_path


def venv_distribution_version(venv, distribution: str) -> Optional[str]:
    """The version of a package installed in *another* virtualenv.

    Read from the `.dist-info` directory name rather than by running that
    interpreter: probing must stay cheap enough for `ln3dp-doctor`, and
    importing haddock3 is not cheap.
    """
    root = Path(venv).expanduser()
    for site_packages in root.glob("lib/python*/site-packages"):
        for info in site_packages.glob(f"{distribution}-*.dist-info"):
            name = info.name[: -len(".dist-info")]
            _, _, version = name.partition("-")
            if version:
                return version
    return None


class Haddock3Predictor(Predictor):
    """Information-driven antibody--antigen docking with HADDOCK3."""

    name = "haddock3"
    role = "Antibody-antigen docking (needs its own virtualenv)"
    paper_section = "2.9"
    farm_prefix = "haddock3_farm"
    ligand_types = ("antibody",)
    extra = "antibody"
    environment = ExecutionEnvironment.VENV

    # Phase 15 step 2. Routing can send rows here -- that part is finished --
    # but write_runner below still raises, and it is called once per farm
    # during Stage B, so one such row would kill an entire run. ln3dp-check
    # reads this and refuses the input before any work is done.
    # HADDOCK3 docks coordinates; it does not fold. This is what holds its
    # farm behind the folding farms in Stage B.
    produces_structures_for_docking = False

    @property
    def venv(self) -> Path:
        return Path(cluster_settings.HADDOCK3_VENV).expanduser()

    def write_runner(self, farm_dir, out_dir, **options) -> None:
        """Write HADDOCK3's `single_case.sh` into `farm_dir`.

        Per case rather than per directory, like AlphaFold2's and unlike
        Boltz-2's: there is no batch mode to amortise, and a docking run is
        long enough that one failure should not take its neighbours with it.

        **Simpler than AlphaFold2's runner in the way that matters.**
        HADDOCK3 is a command-line program, so the whole case runs in this
        project's interpreter and shells out -- no second interpreter, and
        so no `env -u` dance to keep two numpys apart.

        The structures this docks were produced by a *different farm*, on
        GPUs, which Stage B holds this farm behind with `afterok`. A case
        whose coordinates are missing fails with NO_STRUCTURE rather than
        docking nothing and reporting success.
        """
        farm_dir = Path(farm_dir)
        runner = Path(__file__).resolve().parent / "haddock3_runner.py"
        out_dir = Path(out_dir)
        run_dir = out_dir.parent.parent if out_dir.name else out_dir
        cache = options.get("structure_cache") or (run_dir / "structures")
        input_csv = options.get("input_csv") or (run_dir / "input.csv")
        resources = self.resources()

        quota_threshold = options.get("quota_guard_threshold_pct")
        if quota_threshold is not None:
            quota_open = f'''
# Quota guard: live inode usage, not a cached site quota report. A docking
# run writes thousands of models; dying mid-write is worse than deferring.
INODE_PCT=`df --output=ipcent {out_dir} 2>/dev/null | tail -1 | tr -dc '0-9'`
if [ -n "$INODE_PCT" ] && [ "$INODE_PCT" -ge {quota_threshold} ]; then
  echo "Case $ID: deferred - inode usage at ${{INODE_PCT}}% (>= {quota_threshold}%)" >> LOGS/log.$METAJOB_ID
  echo $ID 1 DEFERRED_QUOTA >> STATUSES/status.$METAJOB_ID
else
'''
            quota_close = "\nfi\n"
        else:
            quota_open = ""
            quota_close = ""

        script = f'''#!/bin/bash
# A single case = one directory of antibody-antigen YAMLs, docked with
# HADDOCK3. Generated by ln3d_pipeline.connectors.antibody.

TABLE1=$1
i1=$2

if test -z $N_cases
  then
  N_cases=`cat "$TABLE1" | wc -l`
  fi

if test $i1 -lt 1 -o $i1 -gt $N_cases
  then
  exit
  fi

LINE=`sed -n ${{i1}}p $TABLE1`
ID=`echo "$LINE" | cut -d" " -f1`
SUBDIR=`echo "$LINE" | cut -d" " -f2-`
SUBDIR_NAME=`basename "$SUBDIR"`

# Names this worker's STATUSES, RESULTS and LOGS files: the array task
# under Slurm, or LN3DP_WORKER_ID from an executor with no scheduler.
METAJOB_ID=${{LN3DP_WORKER_ID:-${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}}}

mkdir -p LOGS RESULTS STATUSES

echo "Case $ID: docking directory $SUBDIR with HADDOCK3"
{quota_open}
WORK_DIR={out_dir}/$SUBDIR_NAME
N_DOCKED=0
STATUS=0
REASON="OK"
LAST_REASON=""

for YAML_FILE in "$SUBDIR"/*.yaml; do
  [ -e "$YAML_FILE" ] || continue
  STEM=`basename "$YAML_FILE" .yaml`

  DOCK_OUT=$( python3 {runner} \\
      --yaml "$YAML_FILE" \\
      --input-csv {input_csv} \\
      --cache {cache} \\
      --work-dir "$WORK_DIR" \\
      --results-csv RESULTS/results.$METAJOB_ID.csv \\
      --sampling {int(options.get("sampling", 1000))} \\
      --select {int(options.get("select", 200))} \\
      --ncores {resources.cpus_per_task} 2>&1 )
  DOCK_STATUS=$?
  echo "$DOCK_OUT" >> LOGS/log.$METAJOB_ID

  if [ $DOCK_STATUS -eq 0 ]; then
    N_DOCKED=$((N_DOCKED + 1))
  else
    CASE_REASON=`echo "$DOCK_OUT" | grep -o 'REASON=[A-Z0-9_]*' | head -1 | cut -d= -f2`
    [ -z "$CASE_REASON" ] && CASE_REASON="EXCEPTION"
    echo -e "$STEM\\t$CASE_REASON" >> RESULTS/skipped.$METAJOB_ID.log
    LAST_REASON="$CASE_REASON"
  fi
done

# A batch that docked nothing is a failure even though the loop exited
# cleanly: without this it would be recorded OK and never retried.
if [ $STATUS -eq 0 ] && [ $N_DOCKED -eq 0 ]; then
  STATUS=1
  if [ -n "$LAST_REASON" ]; then REASON="$LAST_REASON"; else REASON="NO_OUTPUT"; fi
fi

echo $ID $STATUS $REASON >> STATUSES/status.$METAJOB_ID
{quota_close}
# Deliberately no trailing "exit": task.run invokes this script with
# `source`, so an exit here would end task.run's own loop after one batch.
'''
        farm_dir.mkdir(parents=True, exist_ok=True)
        path = farm_dir / "single_case.sh"
        path.write_text(script)
        path.chmod(0o755)

    def resources(self) -> FarmResources:
        # gpu_spec stays None. HADDOCK3's docking modules are CPU-parallel --
        # rigid-body docking, semi-flexible refinement, then refinement in
        # explicit solvent -- so a GPU request would only make these jobs
        # queue behind GPU work and then idle the card.
        return FarmResources(
            cpus_per_task=cluster_settings.HADDOCK3_CPUS_PER_TASK,
            mem=cluster_settings.HADDOCK3_MEM_PER_TASK,
            runtime=cluster_settings.HADDOCK3_RUNTIME,
            gpu_spec=None,
        )

    def availability(self) -> Availability:
        venv = self.venv
        remedy = (
            site_remedy(
                f"module load python/3.11.5 && virtualenv {venv} && "
                f"{venv}/bin/pip install haddock3\n",
                f"python3 -m venv {venv} && {venv}/bin/pip install haddock3\n"
                "    Its bundled CNS was verified on linux-x86_64; on another\n"
                "    platform, check that it runs before relying on it.\n",
            ) +
            "    Keep it OUT of this project's venv: haddock3 needs numpy>=2 and "
            "Boltz-2 here runs on 1.26.\n"
            f"    Override the location with LN3DP_HADDOCK3_VENV."
        )

        if venv_python(venv) is None:
            return Availability(
                name=self.name, installed=False,
                detail=f"no virtualenv at {venv}", remedy=remedy,
            )

        found = venv_distribution_version(venv, "haddock3")
        if found is None:
            return Availability(
                name=self.name, installed=False,
                detail=f"virtualenv exists at {venv} but haddock3 is not in it",
                remedy=remedy,
            )

        # Deliberately no CNS check here. CNS is the computational engine for
        # several HADDOCK3 modules, and the pip package ships a pre-built one
        # for linux-x86_64 -- `pip install haddock3` prints "CNS execution
        # passed" when it verifies that at build time, which is a better test
        # than anything done from outside.
        #
        # An earlier version of this probe globbed the venv for a path named
        # "cns" and reported success. It was matching haddock3's own `cns/`
        # source DIRECTORY, not an executable, so it would have reported CNS
        # present on a venv that had none. haddock3 finds the real binary
        # through its own get_cns_executable(), which needs importing haddock
        # -- too slow for a command whose job is to print a table.
        return Availability(
            name=self.name, installed=True, version=found,
            detail=f"virtualenv at {venv}", remedy=remedy,
        )


class ProABC2Tool(Connector):
    """Antibody paratope prediction, as restraints for HADDOCK3.

    Registered as a plain Connector rather than a Predictor or a Validator,
    because it is neither: it produces no structure and assesses none. It
    feeds HADDOCK3. Keeping it visible in its own right means `ln3dp-doctor`
    can report it, instead of a missing virtualenv surfacing as a HADDOCK3
    failure halfway through a run.
    """

    name = "proabc2"
    role = "Antibody paratope prediction (optional; needs its own virtualenv)"
    paper_section = "2.9"
    ligand_types = ("antibody",)
    environment = ExecutionEnvironment.VENV

    #: Only ever consulted for a *conventional* antibody. ProABC-2 takes a
    #: heavy and a light chain, so it cannot serve a single-domain one -- which
    #: is the same chain-count fact `schema.antibody_format` routes on.
    antibody_formats = ("conventional",)

    @property
    def venv(self) -> Path:
        return Path(cluster_settings.PROABC2_VENV).expanduser()

    @property
    def image(self) -> Path:
        """The container image, kept for anyone still running v0.1.2.

        Not the recommended route any more -- see the module docstring -- but
        a deployment that already pulled the image should not be broken by
        this project changing its mind.
        """
        return Path(cluster_settings.PROABC2_IMAGE).expanduser()

    def availability(self) -> Availability:
        venv = self.venv
        remedy = (
            site_remedy(
                f"module load python/3.11.5 hmmer && virtualenv {venv} && \\\n",
                "HMMER from your package manager (apt install hmmer, brew install hmmer),\n"
                f"    then: python3 -m venv {venv} && \\\n",
            ) +
            f"    {venv}/bin/pip install "
            f"'proabc-2 @ git+https://github.com/haddocking/proABC-2@v1.0.1'\n"
            "    Install from git, NOT PyPI: PyPI still serves 0.1.2, which pins\n"
            "    TensorFlow 1.14 and Python 3.7. Keep it out of this project's venv --\n"
            "    it caps at pandas<3 and this project runs pandas 3.\n"
            + site_remedy(
                "    It also needs IgBLAST, which has no module here: stage the NCBI\n"
                "    tarball from a LOGIN node (compute nodes have no internet).\n",
                "    It also needs IgBLAST: NCBI's release tarball, on PATH.\n",
            ) +
            f"    Override the location with LN3DP_PROABC2_VENV."
        )

        if venv_python(venv) is None:
            # Fall back to reporting a v0.1.2 container if one was pulled, so
            # an existing deployment sees "installed" rather than a bare
            # "missing" that contradicts what it has on disk.
            image = self.image
            if apptainer_executable() is not None and image.is_file():
                size_gb = image.stat().st_size / 1e9
                return Availability(
                    name=self.name, installed=True,
                    version=f"v0.1.2 container, {size_gb:.1f} GB",
                    detail=f"{image} (superseded by v1.0.1 in a virtualenv)",
                    remedy=remedy,
                )
            return Availability(
                name=self.name, installed=False,
                detail=f"no virtualenv at {venv}", remedy=remedy,
            )

        found = venv_distribution_version(venv, "proabc_2") or \
            venv_distribution_version(venv, "proabc-2")
        if found is None:
            return Availability(
                name=self.name, installed=False,
                detail=f"virtualenv exists at {venv} but proabc-2 is not in it",
                remedy=remedy,
            )
        return Availability(
            name=self.name, installed=True, version=found,
            detail=f"virtualenv at {venv}", remedy=remedy,
        )
