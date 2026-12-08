"""
Antibody--antigen docking: HADDOCK3, guided by ProABC-2 (paper section 2.9).

Both tools live outside this project's environment, and for different
reasons. Getting that distinction right is the whole point of this module:

* **HADDOCK3** needs numpy >= 2; Boltz-2 in the Alliance wheelhouse runs on
  numpy 1.26, and DockQ pins numpy < 2. Same Python, incompatible packages,
  so it gets its own virtualenv and is called as a subprocess.
* **ProABC-2** pins TensorFlow 1.14 and Python 3.7. Its repository was
  archived in January 2026 and its web service is discontinued. Crucially,
  **this cluster has no Python 3.7 module at all**, so there is no
  interpreter to build a virtualenv around. A container is not a preference
  here; it is the only possibility.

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
from typing import Optional

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.base import (
    Availability,
    Connector,
    ExecutionEnvironment,
    FarmResources,
    Predictor,
    apptainer_executable,
    venv_python,
)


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

    @property
    def venv(self) -> Path:
        return Path(cluster_settings.HADDOCK3_VENV).expanduser()

    def write_runner(self, farm_dir, out_dir, **options) -> None:
        """Not written yet -- this is the remainder of Phase 15.

        Raising beats inheriting Boltz-2's script, which is what happened
        before backends wrote their own: a HADDOCK3 farm was handed a
        `boltz predict` runner and would have docked nothing while reporting
        success for the batch.
        """
        raise NotImplementedError(
            "HADDOCK3's farm runner is not implemented yet. Antibody cases "
            "cannot be submitted until it is; see Phase 15 step 2. It also "
            "needs prepared PDB structures and an ambiguous-restraints file, "
            "neither of which the YAML path produces."
        )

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
            f"module load python/3.11.5 && virtualenv {venv} && "
            f"{venv}/bin/pip install haddock3\n"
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
    can report it, instead of a missing container surfacing as a HADDOCK3
    failure halfway through a run.
    """

    name = "proabc2"
    role = "Antibody paratope prediction (container only)"
    paper_section = "2.9"
    ligand_types = ("antibody",)
    environment = ExecutionEnvironment.CONTAINER

    @property
    def image(self) -> Path:
        return Path(cluster_settings.PROABC2_IMAGE).expanduser()

    def availability(self) -> Availability:
        image = self.image
        remedy = (
            "module load apptainer\n"
            f"    apptainer pull {image} docker://ghcr.io/haddocking/proabc-2:latest\n"
            "    Pull on a LOGIN node -- compute nodes have no internet. A container is\n"
            "    the only route: proABC-2 pins TensorFlow 1.14 / Python 3.7 and this\n"
            "    cluster has no Python 3.7 module.\n"
            "    Override the location with LN3DP_PROABC2_IMAGE."
        )

        if apptainer_executable() is None:
            return Availability(
                name=self.name, installed=False,
                detail="apptainer is not on PATH (module load apptainer)",
                remedy=remedy,
            )
        if not image.is_file():
            return Availability(
                name=self.name, installed=False,
                detail=f"no image at {image}", remedy=remedy,
            )
        size_gb = image.stat().st_size / 1e9
        return Availability(
            name=self.name, installed=True, version=f"image, {size_gb:.1f} GB",
            detail=str(image), remedy=remedy,
        )
