# Pin a stage to the configuration its run started with.
#
# Sourced, not executed, by every stage that works on a run that already
# exists -- before it reads any settings:
#
#     source slurm/pin_run_settings.sh "$@"
#
# WHY. Each stage is a separate process that resolves its settings afresh,
# and a run's stages are separated by however long the queue takes. Editing
# a config file between submitting a run and its Stage D is an ordinary
# thing to do -- you are setting up the next run -- and until this existed
# it silently changed the run already in flight. Nothing warned, because
# nothing was wrong: each stage read the configuration correctly, just not
# the same one.
#
# Stage A writes <run_dir>/settings.toml holding every value that run
# resolved (ln3d_pipeline/config/sources.py, write_record). Pointing
# LN3DP_CONFIG at it makes every later stage resolve the same answers,
# because LN3DP_CONFIG *replaces* the ambient config files rather than
# merging with them. That is what makes this a pin and not a suggestion:
# what is in the submitting user's home directory cannot reach it.
#
# An individual LN3DP_* variable still wins over the pin, deliberately.
# That is the documented precedence, and it is the escape hatch that
# matters in practice: a stage resubmitted by hand with more memory needs
# to be able to say so.
#
# Does nothing when there is no record -- a run from before this existed,
# or one whose Stage A died before writing it -- so those behave as they
# did. Stage A itself must never source this: it is what writes the file.

_ln3dp_run_dir() {
    # Two shapes, because the stages were written at different times:
    # stage_msa takes the run directory positionally, while stages B, C, D
    # and E take `--run-dir <dir>` and forward "$@" to Python without ever
    # parsing it themselves.
    if [[ -n "${1:-}" && -d "${1:-}" ]]; then
        printf '%s' "$1"
        return
    fi
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--run-dir" ]]; then
            printf '%s' "${2:-}"
            return
        fi
        shift
    done
}

_ln3dp_dir="$(_ln3dp_run_dir "$@")"
if [[ -z "$_ln3dp_dir" ]]; then
    echo "[pin] no run directory in the arguments; using ambient config" >&2
elif [[ -f "$_ln3dp_dir/settings.toml" ]]; then
    export LN3DP_CONFIG="$_ln3dp_dir/settings.toml"
    echo "[pin] settings for this run: $LN3DP_CONFIG" >&2
else
    echo "[pin] no settings record in $_ln3dp_dir; using ambient config" >&2
fi

unset _ln3dp_dir
unset -f _ln3dp_run_dir
