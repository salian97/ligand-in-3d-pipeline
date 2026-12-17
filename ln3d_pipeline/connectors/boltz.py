"""
Boltz-2, behind the Predictor protocol.

When it was added, this adapter changed no behaviour. What it gave the
pipeline was the ability to *ask* about Boltz-2 -- its version, whether it
is installed, which ligand types it covers, and where its farms live --
instead of having those facts spelled out as literals in half a dozen
modules.

The paper describes Boltz-2 in sections 2.8 (small-molecule--protein blind
docking) and 2.9 (protein--protein complexes). Section 2.9 also says
antibodies are modelled with HADDOCK3 and nucleic-acid complexes with
AlphaFold3. HADDOCK3 now takes paired antibodies whose epitope is known
(connectors/antibody.py), and AlphaFold2 takes protein complexes when a row
asks for it (connectors/alphafold.py). AlphaFold3 is not implemented, so
Boltz-2 handles nucleic-acid complexes and stays the default for every
ligand type.
"""

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.base import (
    Availability,
    FarmResources,
    Predictor,
    distribution_version,
    module_is_importable,
    site_remedy,
)


class BoltzPredictor(Predictor):
    """Co-folding and binding-affinity prediction with Boltz-2."""

    name = "boltz"
    role = "Co-folding and binding affinity"
    paper_section = "2.8, 2.9"
    farm_prefix = "boltz2_farm"

    # Explicit, and notably WITHOUT `antibody`. Section 2.9 says antibodies
    # "are not suitable for modeling by Boltz-2" because antibody-antigen
    # recognition involves flexible, multi-domain interfaces and induced-fit
    # loop rearrangements; they route to HADDOCK3 instead. Until this list was
    # written out, Boltz-2 silently claimed them -- manuscript edit item 1.
    # "antibody" is here for single-domain antibodies only -- VHH, nanobodies,
    # VNAR, human dAbs. Which antibodies arrive is decided by ANTIBODY_ROUTES
    # in the registry, not here; this declares only that Boltz-2 can model one
    # when it is sent, so an explicit `Prediction Backend: boltz` on an
    # antibody row is a legal request rather than a refusal.
    ligand_types = ("small_molecule", "protein", "antibody", "dna", "rna")

    # Not an extra. Boltz is installed separately under its own licence, and
    # the paper says as much -- "The Ln3DP does not come bundled with Boltz-2
    # but it does have the software to manage YAML file generation and
    # Boltz-2 calls" (section 2.8).
    extra = ""

    def resources(self) -> FarmResources:
        # Read when called, not at import, so a test or a future caller that
        # overrides a setting is not ignored -- see cluster_settings' header.
        return FarmResources(
            cpus_per_task=cluster_settings.CPUS_PER_TASK,
            mem=cluster_settings.MEM_PER_TASK,
            runtime=cluster_settings.RUNTIME_FARM_JOB,
            gpu_spec=cluster_settings.GPU_SPEC,
        )

    def oom_retry_mem(self) -> str:
        # Its own setting, which predates the per-backend default and which a
        # deployment may already have tuned.
        return cluster_settings.MEM_PER_TASK_OOM_RETRY

    def write_runner(self, farm_dir, out_dir, **options) -> None:
        """The batch runner this pipeline has always used.

        One `boltz predict` per *directory* of YAMLs rather than per file, so
        the checkpoint load and imports are paid once per batch instead of
        once per case, then a per-file consolidation pass because Boltz can
        skip one unembeddable case and still exit 0 for the batch.

        Deliberately a thin delegation: this behaviour predates the connector
        interface and the golden farm tests pin it, so wrapping it must not
        change a byte of the generated script.
        """
        from pathlib import Path as _Path

        from ln3d_pipeline.framework.meta_farm_integration import MetaFarmIntegration

        MetaFarmIntegration.create_batch_case_script(
            output_path=str(_Path(farm_dir) / "single_case.sh"),
            out_dir=str(out_dir),
            # The YAMLs already carry precomputed `msa:` references, so the
            # compute node never needs the MSA server -- which is just as
            # well, since it has no internet.
            boltz_extra_args=options.get("boltz_extra_args", ""),
            quota_guard_threshold_pct=options.get("quota_guard_threshold_pct"),
            output_format=options.get("output_format", "files"),
            materialize_run_dir=options.get("materialize_run_dir"),
        )

    def availability(self) -> Availability:
        installed_version = distribution_version("boltz")
        if installed_version is None and module_is_importable("boltz"):
            # Present but with no distribution metadata, which happens when
            # software arrives as an environment module rather than a wheel.
            installed_version = "unknown version"
        return Availability(
            name=self.name,
            installed=installed_version is not None,
            version=installed_version or "",
            detail="installed separately under its own licence",
            remedy=site_remedy(
                "pip install --no-index boltz   # Alliance wheelhouse\n"
                "    see docs/environment.md -- boltz does not declare "
                "cuequivariance_torch or triton, which it needs",
                "pip install boltz   # PyPI; folding needs an NVIDIA GPU with CUDA\n"
                "    see docs/environment.md -- boltz does not declare "
                "cuequivariance_torch or triton, which it needs\n"
                "    On a Mac, prepare inputs here and fold on a machine with a GPU.",
            ),
        )
