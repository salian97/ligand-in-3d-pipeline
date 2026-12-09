"""
Reason-code -> retry decision table for Stage C (ln3d_pipeline.orchestrate).

Replaces the old workflow's manual notebook-based failure triage
(notebooks/2026-06-17-findFailedRuns.ipynb in 03-06-2026-boltz2-run, where a
human read realtime_boltz_log.csv and typed a free-text Diagnosis for each
failure) with a fixed, auditable table keyed on the same reason codes
ln3d_pipeline.framework.farm_status already produces.
"""

from enum import Enum


class Decision(str, Enum):
    SUCCESS = "SUCCESS"
    RETRY = "RETRY"
    RETRY_BUMPED_MEMORY = "RETRY_BUMPED_MEMORY"
    PERMANENT_FAIL = "PERMANENT_FAIL"


# farm_status reason code -> decision on first occurrence.
# OOM gets its own bumped-memory profile; everything else that's retried uses
# the standard resource profile (see ln3d_pipeline/config/cluster_settings.py).
REASON_DECISIONS = {
    # -- produced by any backend ----------------------------------------
    "OK": Decision.SUCCESS,
    "BAD_INPUT": Decision.PERMANENT_FAIL,       # malformed input won't fix itself on retry
    "OOM": Decision.RETRY_BUMPED_MEMORY,
    "DISK_QUOTA": Decision.RETRY,
    "DEFERRED_QUOTA": Decision.RETRY,
    "EXCEPTION": Decision.RETRY,                # covers observed MSA-server-error-type failures
    "UNKNOWN": Decision.RETRY,
    "NO_OUTPUT": Decision.RETRY,
    "NOT_RUN": Decision.RETRY,                  # never got a real attempt
    "TIMEOUT_OR_KILLED": Decision.RETRY,        # killed by walltime, not evidence of bad input
    # A batch could not rebuild its own YAML inputs from case_manifest.csv
    # (see ln3d_pipeline.materialize). RETRY because the plausible causes are
    # transient and node-local -- a full or unwritable $SLURM_TMPDIR, a
    # momentarily unreadable manifest on a shared filesystem -- and a second
    # attempt usually lands on a different node. A genuinely corrupt manifest
    # will exhaust the rounds and be reported, which is the right outcome for
    # something no retry can fix.
    "MATERIALIZE_FAILED": Decision.RETRY,

    # -- HADDOCK3 only (ln3d_pipeline.connectors.antibody) ---------------
    # Added before the runner that emits them, because decide() raises on an
    # unmapped code: a reason code with no entry here does not degrade to a
    # guess, it stops Stage C. That is the intended behaviour, and it means
    # the table has to lead the runner rather than follow it.
    #
    # All three are PERMANENT_FAIL, and for the same reason: none of them is
    # a transient resource problem. Retrying would burn a GPU-free but still
    # real 12-hour CPU allocation to reach the identical conclusion.
    "CNS_FAILURE": Decision.PERMANENT_FAIL,
    "UNSUPPORTED_ANTIBODY": Decision.PERMANENT_FAIL,
    "NO_RESTRAINTS": Decision.PERMANENT_FAIL,
    # The folding farm this case depended on produced nothing for it. The
    # dependency is afterok, so a *farm-wide* failure never reaches here;
    # this is the per-case version, and a second docking attempt cannot
    # conjure coordinates that were never written.
    "NO_STRUCTURE": Decision.PERMANENT_FAIL,

    # -- AlphaFold2 only (ln3d_pipeline.connectors.alphafold) -------------
    # Same discipline as above: the table leads the runner, because decide()
    # raises on an unmapped code rather than guessing.
    #
    # The split that matters here is between a case AlphaFold2 cannot model
    # and a deployment that cannot run AlphaFold2 at all. Both are
    # PERMANENT_FAIL per case -- neither improves on a second attempt -- but
    # only the second is systemic, and conflating them would report one
    # missing parameter directory as thousands of independent failures.
    "NO_MSA": Decision.PERMANENT_FAIL,          # cached alignment absent or unusable
    "UNSUPPORTED_CASE": Decision.PERMANENT_FAIL,  # a ligand AlphaFold2 has no pathway for
    "MISSING_PARAMS": Decision.PERMANENT_FAIL,  # systemic: no model weights on this machine
    "AF2_IMPORT_FAILURE": Decision.PERMANENT_FAIL,  # systemic: its venv is broken or absent
}

#: Reason codes that mean the *deployment* is broken, not the case. Every
#: case will hit them identically, so a run that reports one has nothing to
#: gain from continuing -- but each is still PERMANENT_FAIL above, because
#: the per-case decision genuinely is "do not retry this". Stage C reports
#: these separately so 258 antibody cases failing on one missing shared
#: library reads as one problem rather than 258.
SYSTEMIC_REASONS = frozenset({
    "CNS_FAILURE",          # HADDOCK3's docking engine will not start
    "MISSING_PARAMS",       # AlphaFold2 has no weights to load
    "AF2_IMPORT_FAILURE",   # AlphaFold2's virtualenv is absent or broken
})

# A case that OOMs again *on* its bumped-memory retry is treated as permanently
# failed regardless of remaining rounds: more rounds at the same or higher
# memory won't fix a fundamentally-too-large complex.
OOM_RETRY_EXHAUSTED = Decision.PERMANENT_FAIL


def decide(reason: str, *, already_retried_with_bumped_memory: bool = False) -> Decision:
    """
    Look up the retry decision for one case's farm_status reason code.

    Args:
        reason: One of ln3d_pipeline.framework.farm_status's reason codes.
        already_retried_with_bumped_memory: True if this case already ran
            once under the OOM bumped-memory profile (see
            ln3d_pipeline.orchestrate's per-round case tracking).

    Returns:
        The Decision to apply this round.
    """
    if reason == "OOM" and already_retried_with_bumped_memory:
        return OOM_RETRY_EXHAUSTED
    try:
        return REASON_DECISIONS[reason]
    except KeyError:
        # An unrecognized reason code is a framework/config drift signal, not
        # a case-level problem — surface it rather than guessing silently.
        raise ValueError(
            f"No retry decision configured for farm_status reason {reason!r}. "
            f"Known reasons: {sorted(REASON_DECISIONS)}"
        )
