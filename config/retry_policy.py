"""
Reason-code -> retry decision table for Stage C (drugbank_pipeline.orchestrate).

Replaces the old workflow's manual notebook-based failure triage
(notebooks/2026-06-17-findFailedRuns.ipynb in 03-06-2026-boltz2-run, where a
human read realtime_boltz_log.csv and typed a free-text Diagnosis for each
failure) with a fixed, auditable table keyed on the same reason codes
drugbank_pipeline.framework.farm_status already produces.
"""

from enum import Enum


class Decision(str, Enum):
    SUCCESS = "SUCCESS"
    RETRY = "RETRY"
    RETRY_BUMPED_MEMORY = "RETRY_BUMPED_MEMORY"
    PERMANENT_FAIL = "PERMANENT_FAIL"


# farm_status reason code -> decision on first occurrence.
# OOM gets its own bumped-memory profile; everything else that's retried uses
# the standard resource profile (see config/cluster_settings.py).
REASON_DECISIONS = {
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
}

# A case that OOMs again *on* its bumped-memory retry is treated as permanently
# failed regardless of remaining rounds: more rounds at the same or higher
# memory won't fix a fundamentally-too-large complex.
OOM_RETRY_EXHAUSTED = Decision.PERMANENT_FAIL


def decide(reason: str, *, already_retried_with_bumped_memory: bool = False) -> Decision:
    """
    Look up the retry decision for one case's farm_status reason code.

    Args:
        reason: One of drugbank_pipeline.framework.farm_status's reason codes.
        already_retried_with_bumped_memory: True if this case already ran
            once under the OOM bumped-memory profile (see
            drugbank_pipeline.orchestrate's per-round case tracking).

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
