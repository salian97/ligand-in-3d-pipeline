"""Small shared helper for submitting a single (non-array) sbatch job and
capturing its job id, used by bin/submit_pipeline.sh's Python callers and by
Stage C to submit Stage D and to self-chain the next round of Stage C."""

import re
import subprocess
from pathlib import Path
from typing import List, Optional

_JOBID_RE = re.compile(r"Submitted batch job (\d+)")


def submit_sbatch(
    script_path: Path,
    args: Optional[List[str]] = None,
    *,
    dependency_job_ids: Optional[List[str]] = None,
    dependency_type: str = "afterany",
    sbatch_overrides: Optional[List[str]] = None,
) -> str:
    """
    Submit a single sbatch script (not an array job), optionally depending
    on one or more prior job ids, and return the new job id.

    afterany (the default) is deliberate, not afterok: a metajob that hits
    its own walltime exits non-zero at the SLURM level even when it produced
    perfectly good STATUSES/status.* entries worth analyzing, and afterok
    risks the dependency never being satisfied, silently killing the chain.

    sbatch_overrides: extra sbatch CLI flags (e.g. ["-A", "your-account", "-t",
    "0:10:00"]) inserted before the script path. These take precedence over
    whatever static #SBATCH directives are in the script file itself -- see
    ln3d_pipeline.print_settings for why ln3d_pipeline/config/cluster_settings.py has
    to reach a .sh file this way rather than being imported by it directly.
    """
    cmd = ["sbatch"]
    if dependency_job_ids:
        cmd.append(f"--dependency={dependency_type}:{':'.join(dependency_job_ids)}")
    cmd.extend(sbatch_overrides or [])
    cmd.append(str(script_path))
    cmd.extend(args or [])

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    match = _JOBID_RE.search(result.stdout)
    if not match:
        raise RuntimeError(f"Could not parse job id from sbatch output: {result.stdout!r}")
    return match.group(1)
