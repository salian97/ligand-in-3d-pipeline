"""
Print ln3d_pipeline/config/cluster_settings.py's sbatch-relevant values as bash-sourceable
`KEY=value` lines.

SLURM's #SBATCH directives are parsed directly out of a script file before
it runs, so they can't be computed at runtime from within that script --
meaning cluster_settings.py can't simply be "read" by a .sh file the way
Python code reads it. This script is the bridge: bin/*.sh and
slurm/stage_a_generate_yamls.sh eval its output to get real bash variables,
then pass them as explicit `sbatch --account=... --time=...` CLI overrides,
which take precedence over whatever static #SBATCH defaults are baked into
each script file. That keeps cluster_settings.py the actual single source
of truth in practice, while the static directives remain valid,
self-documenting fallbacks for running a script directly.

Usage:
    eval "$(python -m ln3d_pipeline.print_settings)"
    echo "$SLURM_ACCOUNT $RUNTIME_STAGE_A"
"""

from ln3d_pipeline.config import cluster_settings

_EXPORTED = [
    "SLURM_ACCOUNT",
    "MAIL_USER",
    "MAIL_TYPE",
    "GPU_SPEC",
    "CPUS_PER_TASK",
    "MEM_PER_TASK",
    "MEM_PER_TASK_OOM_RETRY",
    "RUNTIME_STAGE_A",
    "RUNTIME_FARM_JOB",
    "RUNTIME_STAGE_B",
    "RUNTIME_STAGE_MSA",
    "MSA_JOB_CPUS",
    "MSA_JOB_MEM",
    "RUNTIME_STAGE_C",
    "RUNTIME_STAGE_D",
    "RUNTIME_STAGE_E",
    "VENV_PATH",
    "DEFAULT_MAX_ROUNDS",
    "MSA_SERVER_URL",
    "MSA_PRECOMPUTE_WORKERS",
    # Read back rather than taken from the flag, so the run announces the
    # value the pipeline will actually use -- including when it came from
    # LN3DP_OUTPUT_FORMAT in the environment rather than the command line.
    "OUTPUT_FORMAT",
    # Same reasoning, and for a while it was the counter-example: the shell
    # branched on LN3DP_MATERIALIZE_INPUTS straight from the environment, so a
    # value set in a config file reached Python and not the shell. The two
    # then disagreed silently -- Python built inputs per batch while the shell
    # left the MSA cache unpacked and patched a directory that never existed.
    "MATERIALIZE_INPUTS",
]


def main() -> None:
    for name in _EXPORTED:
        value = getattr(cluster_settings, name)
        if isinstance(value, bool):
            # `[[ "$X" == "1" ]]` is how the shell asks. Printing True/False
            # would make every boolean read as set, because both are non-empty.
            value = 1 if value else 0
        print(f"{name}={value}")
    print(f"MODULES=\"{' '.join(cluster_settings.MODULES)}\"")
    print(f"MSA_MODULES=\"{' '.join(cluster_settings.MSA_MODULES)}\"")

    # Where alignments come from, resolved once here rather than guessed by
    # each caller. bin/submit_pipeline.sh needs the answer before it does
    # anything, because it decides the shape of the run: the ColabFold
    # server runs inline on this login node, while a local MMseqs2 search
    # has to become its own job with Stage B held behind it.
    #
    # An empty name means no usable provider -- which only happens when one
    # was named explicitly and is not installed. Reported as a value rather
    # than raised, so the shell can fail with its own message before a
    # single job is submitted; `ln3dp-doctor` prints the remedy.
    # How farms will run, resolved here for the same reason: an executor
    # with no scheduler changes the shape of the whole run, since every
    # stage then runs in the submitting shell instead of being submitted.
    # Empty means none is usable; the shell says so and stops.
    from ln3d_pipeline import executors

    try:
        executor = executors.resolve()
    except executors.ExecutorError:
        print("EXECUTOR=")
        print("EXECUTOR_HAS_SCHEDULER=1")
    else:
        print(f"EXECUTOR={executor.name}")
        print(f"EXECUTOR_HAS_SCHEDULER={1 if executor.has_scheduler else 0}")

    from ln3d_pipeline import msa

    try:
        provider = msa.resolve_provider()
    except msa.MsaError:
        print("MSA_PROVIDER_NAME=")
        print("MSA_NEEDS_COMPUTE_NODE=0")
    else:
        print(f"MSA_PROVIDER_NAME={provider.name}")
        print(f"MSA_NEEDS_COMPUTE_NODE={1 if provider.needs_compute_node else 0}")


if __name__ == "__main__":
    main()
