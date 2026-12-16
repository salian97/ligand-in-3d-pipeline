"""
Meta-Farm integration for parallelization.
Generates table.dat and related files for meta-farm job scheduling.
"""

import os
from typing import List, Dict, Any, Optional


class MetaFarmIntegration:
    """
    Integrates Boltz-2 YAML generation with meta-farm for parallelized execution.
    Generates table.dat files that list cases to be processed.
    """
    
    @staticmethod
    def generate_table_dat(
        yaml_files: List[str],
        output_path: str,
        yaml_base_dir: Optional[str] = None
    ) -> None:
        """
        Generate table.dat file for meta-farm.
        
        Each line in table.dat represents one case (YAML file to process).
        Format: {case_id} {command}
        
        Args:
            yaml_files: List of YAML file paths to process
            output_path: Path to write table.dat file
            yaml_base_dir: Optional base directory for relative paths
                          If provided, paths will be relative to this directory
        """
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        with open(output_path, 'w') as f:
            for case_id, yaml_file in enumerate(yaml_files, 1):
                # Convert to relative path if base directory provided
                if yaml_base_dir:
                    yaml_file = os.path.relpath(yaml_file, yaml_base_dir)
                
                # Format: case_id command_to_run_yaml
                # The actual boltz command will be implemented in single_case.sh
                line = f"{case_id} {yaml_file}\n"
                f.write(line)
    
    @staticmethod
    def generate_table_dat_by_directory(
        yaml_output_dir: str,
        output_path: str,
        relative_paths: bool = True
    ) -> None:
        """
        Generate table.dat from YAML directory structure.
        
        Scans subdirectories in yaml_output_dir and lists all .yaml files.
        
        Args:
            yaml_output_dir: Root directory containing YAML files in subdirectories
            output_path: Path to write table.dat
            relative_paths: Use relative paths (True) or absolute paths (False)
        """
        yaml_files = []
        
        # Collect all YAML files from subdirectories
        for subdir in sorted(os.listdir(yaml_output_dir)):
            subdir_path = os.path.join(yaml_output_dir, subdir)
            if os.path.isdir(subdir_path):
                for yaml_file in sorted(os.listdir(subdir_path)):
                    if yaml_file.endswith('.yaml'):
                        full_path = os.path.join(subdir_path, yaml_file)
                        yaml_files.append(full_path)
        
        # Generate table.dat
        base_dir = yaml_output_dir if relative_paths else None
        MetaFarmIntegration.generate_table_dat(yaml_files, output_path, base_dir)

    @staticmethod
    def generate_table_dat_by_subdirectory(
        yaml_output_dir: str,
        output_path: str,
        relative_paths: bool = True
    ) -> None:
        """
        Generate table.dat where each CASE is a whole subdirectory of YAML
        files, not an individual file - for use with create_batch_case_script.

        This matters at scale: boltz predict accepts a directory of YAML
        files directly and loads the model checkpoint once for the whole
        directory, instead of once per file. For a large combinatorial farm
        where a "chunk" of ~100 YAMLs share one protein (see
        BoltzYAMLGenerator), this amortizes checkpoint-load/import overhead
        (which can dominate wall-clock time when it's paid per file) across
        every file in that chunk.

        Args:
            yaml_output_dir: Root directory containing YAML files in subdirectories
            output_path: Path to write table.dat
            relative_paths: Use relative paths (True) or absolute paths (False)
        """
        subdirs = []
        for subdir in sorted(os.listdir(yaml_output_dir)):
            subdir_path = os.path.join(yaml_output_dir, subdir)
            if os.path.isdir(subdir_path):
                subdirs.append(subdir_path)

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w') as f:
            for case_id, subdir_path in enumerate(subdirs, 1):
                path = os.path.relpath(subdir_path, yaml_output_dir) if relative_paths else subdir_path
                f.write(f"{case_id} {path}\n")

    @staticmethod
    def create_single_case_script(
        output_path: str,
        boltz_command_template: str = "boltz2 {yaml_file}",
        working_dir_prefix: str = "RUN",
        capture_log: bool = True,
        output_check_pattern: Optional[str] = None,
        per_case_subdir: bool = True,
    ) -> None:
        """
        Create a customized single_case.sh for meta-farm execution.

        This generates a bash script that processes one YAML file per case,
        and records the outcome of every case to STATUSES/status.$METAJOB_ID
        (the same convention meta-farm's own resubmit.run/Status.run read),
        so that successes and failures can be tracked and resubmitted.

        Each line written to STATUSES/status.$METAJOB_ID has the form:
            <case_id> <exit_status> <reason>
        where <reason> is "OK" on success, or one of OOM / EXCEPTION /
        BAD_INPUT / NO_OUTPUT / UNKNOWN on failure. Use
        ln3d_pipeline.framework.farm_status to aggregate these into a summary.

        Args:
            output_path: Path to write single_case.sh
            boltz_command_template: Template for boltz command (use {yaml_file} placeholder)
            working_dir_prefix: Prefix for per-case working directories (only used if
                per_case_subdir is True)
            capture_log: If True (default), capture the boltz command's stdout/stderr
                and use it to classify failures (OOM/exception/bad input/unknown).
                If False, output streams to the shared meta-job log instead and
                failures are only classified by exit status (as UNKNOWN).
            output_check_pattern: Optional bash glob pattern for the expected Boltz-2
                output, e.g. "boltz_results_$YAML_STEM/predictions/$YAML_STEM/*.cif".
                If per_case_subdir is True the pattern is evaluated inside the case's
                working directory; if False it is evaluated as-is (typically an
                absolute path under a shared --out_dir), so include the shared output
                directory in the pattern yourself in that case. If given, a case that
                exits 0 but produces no matching file is marked as a failure with
                reason NO_OUTPUT (Boltz-2 can exit 0 without writing a structure).
                $YAML_STEM (yaml filename without extension) and $ID are available
                for use in the pattern. Leave as None to skip this check.
            per_case_subdir: If True (default), create and cd into a separate
                {working_dir_prefix}$ID directory per case, and capture its log to
                a per-case case.log file inside it. If False, no per-case directory
                or per-case log file is created at all; the boltz command's combined
                stdout/stderr is instead appended (with a "=== CASE $ID ===" marker)
                to a single shared per-metajob log, LOGS/log.$METAJOB_ID. Per
                meta-farm's own guidance, use False for very large farms (tens of
                thousands of cases or more), since creating a directory and a log
                file per case at that scale can put excessive strain on a shared
                filesystem.
        """
        if capture_log:
            classify_source = "case.log" if per_case_subdir else "<<< \"$OUTPUT\""
            classify_block = f'''
# Classify the failure using the captured output (best-effort pattern match)
REASON="OK"
if [ $STATUS -ne 0 ]; then
  if grep -qiE "CUDA out of memory|CUDA error: out of memory|RuntimeError: CUDA out of memory" {classify_source}; then
    REASON="OOM"
  elif grep -qE "^Traceback \\(most recent call last\\)" {classify_source}; then
    REASON="EXCEPTION"
  elif grep -qiE "FileNotFoundError|yaml\\.scanner\\.ScannerError|yaml\\.parser\\.ParserError" {classify_source}; then
    REASON="BAD_INPUT"
  else
    REASON="UNKNOWN"
  fi
fi
'''
        else:
            classify_block = '''
REASON="OK"
if [ $STATUS -ne 0 ]; then
  REASON="UNKNOWN"
fi
'''

        if output_check_pattern:
            output_check_block = f'''
# Verify the expected Boltz-2 output was actually produced
# (a nonzero exit code is not the only way this can fail: boltz2 can
# exit 0 without writing a structure)
if [ $STATUS -eq 0 ]; then
  if ! ls {output_check_pattern} >/dev/null 2>&1; then
    STATUS=1
    REASON="NO_OUTPUT"
  fi
fi
'''
        else:
            output_check_block = ""

        header = f'''#!/bin/bash
# A single case computation for Boltz-2 execution
# Generated by Boltz-2 Framework

TABLE1=$1
i1=$2

# Total number of cases:
if test -z $N_cases
  then
  N_cases=`cat "$TABLE1" | wc -l`
  fi

# Exit if case ID is out of range
if test $i1 -lt 1 -o $i1 -gt $N_cases
  then
  exit
  fi

# Extract the $i1-th line from table
LINE=`sed -n ${{i1}}p $TABLE1`

# Parse case ID and YAML file
ID=`echo "$LINE" | cut -d" " -f1`
YAML_FILE=`echo "$LINE" | cut -d" " -f2-`
YAML_STEM=`basename "$YAML_FILE"`
YAML_STEM=${{YAML_STEM%.yaml}}

# Names this worker's STATUSES, RESULTS and LOGS files: the array task
# under Slurm, or LN3DP_WORKER_ID from an executor with no scheduler.
METAJOB_ID=${{LN3DP_WORKER_ID:-${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}}}

echo "Case $ID: Processing $YAML_FILE"
'''

        if per_case_subdir:
            body = f'''
# Create per-case working directory
mkdir -p {working_dir_prefix}$ID
cd {working_dir_prefix}$ID

# Execute boltz command
{boltz_command_template} {"> case.log 2>&1" if capture_log else ""}

# Capture exit status
STATUS=$?
{classify_block}{output_check_block}
cd ..
'''
        else:
            capture = (
                'OUTPUT=$( { ' + boltz_command_template + '; } 2>&1 )\nSTATUS=$?'
                if capture_log
                else f'{boltz_command_template}\nSTATUS=$?'
            )
            log_append = '''
mkdir -p LOGS
{
  echo "=== CASE $ID ($YAML_FILE, metajob $METAJOB_ID) ==="
  echo "$OUTPUT"
  echo "=== END CASE $ID STATUS=$STATUS ==="
} >> LOGS/log.$METAJOB_ID
''' if capture_log else ""
            body = f'''
# No per-case working directory (this farm is large enough that meta-farm's
# own guidance recommends against creating one file/dir per case):
{capture}
{classify_block}{output_check_block}{log_append}'''

        footer = '''
# Saving all current metajob statuses to a single file with a unique name:
mkdir -p STATUSES
echo $ID $STATUS $REASON >> STATUSES/status.$METAJOB_ID

# Deliberately no trailing "exit $STATUS" here: task.run invokes this script
# with `source`, not as a subprocess, so an exit here would terminate
# task.run's own while loop after this one case instead of just ending this
# case - silently turning META mode into "one case per job" for every
# metajob. Matches meta-farm's own stock single_case.sh template, which
# also has no trailing exit for the same reason.
'''
        script_content = header + body + footer

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(script_content)

        # Make script executable
        os.chmod(output_path, 0o755)

    @staticmethod
    def create_batch_case_script(
        output_path: str,
        out_dir: str,
        boltz_extra_args: str = "",
        framework_dir: Optional[str] = None,
        quota_guard_threshold_pct: Optional[int] = 97,
        output_format: str = "files",
        materialize_run_dir: Optional[str] = None,
    ) -> None:
        """
        Create a single_case.sh where each case is a whole directory of YAML
        files (see generate_table_dat_by_subdirectory), calling `boltz predict
        <directory> --out_dir <out_dir>` once per case instead of once per
        file - amortizing checkpoint-load/import overhead across every file
        in that directory.

        Because boltz can silently skip an individual unprocessable file
        within a batch (e.g. a ligand SMILES it can't embed) while still
        exiting 0 for the batch as a whole, per-file success/failure is not
        reflected by the batch's own exit code. So after each batch
        completes, this script loops over every YAML file that was supposed
        to be in it and runs ln3d_pipeline.framework.consolidate_case_result on
        each: that writes one CSV row per successfully-produced structure to
        RESULTS/results.$METAJOB_ID.csv (confidence/plddt/affinity data,
        keeping only the .cif file on disk - see consolidate_case_result.py
        for why: at hundreds of thousands of cases, boltz's ~10 companion
        files per case can blow a filesystem's file-count quota well before
        its size quota), and logs any file that produced no structure to
        RESULTS/skipped.$METAJOB_ID.log rather than silently losing that
        information. Batch-level STATUSES/status.$METAJOB_ID logging (still
        exactly "<case_id> <exit_status> <reason>", read by
        ln3d_pipeline.framework.farm_status and meta-farm's own resubmit.run/
        Status.run) is unaffected by this - it reflects whether the batch
        invocation itself succeeded, not individual per-file outcomes.

        Args:
            output_path: Path to write single_case.sh
            out_dir: Shared --out_dir passed to boltz predict for every batch.
                Must be the same directory used across the whole farm - do
                not point different metajobs at different out_dirs, since
                boltz names each batch's own subtree after the input
                directory's name (e.g. out_dir/boltz_results_000000/...), so
                batches never collide there regardless.
            boltz_extra_args: Extra arguments appended to the boltz predict
                command line (e.g. "--use_msa_server" if compute nodes have
                internet - see "Handling MSAs" in the README; leave empty if
                YAMLs already carry precomputed msa: references).
            framework_dir: Directory containing consolidate_case_result.py.
                Defaults to wherever this ln3d_pipeline.framework package itself is
                installed. Invoked by absolute file path (not `python3 -m
                ln3d_pipeline.framework.consolidate_case_result`) deliberately: a
                real farm job runs from the farm directory with whatever
                environment job_script.sh set up, which has no reason to
                include this project on PYTHONPATH, so `-m` resolution would
                fail there even though it works fine when tested by hand from
                the project directory - exactly the gap that let an earlier
                version of this script silently fail every single
                consolidation call in production while working perfectly in
                every manual test.
            quota_guard_threshold_pct: If the shared filesystem's inode usage
                (checked live via `df --output=ipcent`, not a cached quota
                report) is at or above this percentage, a batch is deferred
                (logged as DEFERRED_QUOTA, retried on a later resubmit)
                instead of attempting `boltz predict`, which would otherwise
                risk dying mid-write and orphaning its cache - exactly the
                failure mode cleanup_batch_cache.py exists to clean up after.
                Checked both before AND after the defensive pre-batch sweep
                below reclaims space, so a batch only defers if that sweep
                wasn't enough on its own. Set to None to disable this check
                entirely.
            output_format: "sqlite", "zip" or "files". Anything but "files"
                moves each structure into RESULTS/structures.$METAJOB_ID.<ext>
                as it is consolidated and deletes the loose copy. One
                container per metajob, exactly like results.$METAJOB_ID.csv
                beside it and for the same reason: consolidation runs inside
                the farm with many metajobs at once, and a shared container
                would mean lock contention or a corrupt archive. Stage D
                merges them.
            materialize_run_dir: If given, each batch rebuilds its own YAML
                inputs from case_manifest.csv into $SLURM_TMPDIR immediately
                before running, instead of reading files Stage A wrote up
                front (see ln3d_pipeline.materialize). That is one inode per
                case saved for the whole life of the run -- 400,000 of them
                on a run that size -- and because $SLURM_TMPDIR is
                node-local, the rebuilt copies never count against the
                shared filesystem's quota at all.
        """
        if framework_dir is None:
            framework_dir = os.path.dirname(os.path.abspath(__file__))
        consolidate_script = os.path.join(framework_dir, "consolidate_case_result.py")
        cleanup_script = os.path.join(framework_dir, "cleanup_batch_cache.py")
        materialize_script = os.path.join(
            os.path.dirname(framework_dir), "materialize.py"
        )

        # Rebuild this batch's inputs on node-local storage, and point the
        # rest of the script at them. $SUBDIR_NAME is left alone: it is the
        # batch code, which is what boltz names its output tree after and
        # what consolidation looks the results up by.
        #
        # A failure here is terminal for the batch rather than something to
        # run boltz through anyway -- `boltz predict` on a directory that
        # does not exist produces a confusing error that gets classified as
        # UNKNOWN and retried three more times to fail identically.
        if materialize_run_dir:
            # Structured exactly like the quota guard below -- an if/else
            # wrapping the rest of the case rather than an early return.
            # task.run *sources* this script, so `exit` would end the
            # metajob's whole loop after one batch, and `return` at top level
            # behaves differently depending on how it was invoked. The
            # existing guard already solved this; copying it is safer than
            # inventing a second answer.
            materialize_open = f'''
# Rebuild this batch's YAML inputs on node-local storage (see
# ln3d_pipeline/materialize.py). They never touch the shared filesystem, so
# they never count against its file-count quota, and SLURM removes them with
# the job whether it succeeds, fails or is killed.
BATCH_INPUT_ROOT="${{SLURM_TMPDIR:-/tmp}}/ln3dp-inputs-$$-$SUBDIR_NAME"
MATERIALIZED=`python3 {materialize_script} \\
    --run-dir {materialize_run_dir} \\
    --subdir "$SUBDIR_NAME" \\
    --dest "$BATCH_INPUT_ROOT" 2>> LOGS/log.$METAJOB_ID`
MATERIALIZE_RC=$?

if [ $MATERIALIZE_RC -ne 0 ] || [ -z "$MATERIALIZED" ]; then
  echo "Case $ID: could not rebuild inputs for $SUBDIR_NAME - see LOGS/log.$METAJOB_ID" >> LOGS/log.$METAJOB_ID
  echo $ID 1 MATERIALIZE_FAILED >> STATUSES/status.$METAJOB_ID
  rm -rf "$BATCH_INPUT_ROOT"
else
SUBDIR="$MATERIALIZED"
echo "Case $ID: rebuilt inputs into $SUBDIR" >> LOGS/log.$METAJOB_ID
'''
            # A metajob runs many batches in sequence, so each one's inputs
            # are removed as it finishes rather than accumulating on the node
            # for the job's whole walltime.
            materialize_close = '''
rm -rf "$BATCH_INPUT_ROOT"
fi
'''
        else:
            materialize_open = ""
            materialize_close = ""

        # Kept out of the script when aggregation is off so the generated
        # file is byte-identical to the one the golden farm tests pin.
        container_args = ""
        if output_format and output_format != "files":
            suffix = {"sqlite": "sqlite", "zip": "zip"}.get(output_format, output_format)
            container_args = (
                f' \\\n    --structures RESULTS/structures.$METAJOB_ID.{suffix}'
                f' \\\n    --output-format {output_format}'
            )

        quota_guard_enabled = quota_guard_threshold_pct is not None
        if quota_guard_enabled:
            quota_guard_open = f'''
# Quota guard: check LIVE inode usage (not a cached site quota report) after
# the defensive sweep above has had a chance to free space. A batch crashing
# mid-write from a full filesystem is worse than not running it at all - see
# cleanup_batch_cache.py's module docstring for why this compounds - so
# defer instead of risking that.
INODE_PCT=`df --output=ipcent {out_dir} 2>/dev/null | tail -1 | tr -dc '0-9'`
QUOTA_OK=1
if [ -n "$INODE_PCT" ] && [ "$INODE_PCT" -ge {quota_guard_threshold_pct} ]; then
  QUOTA_OK=0
fi

if [ "$QUOTA_OK" -eq 0 ]; then
  echo "Case $ID: deferred - inode usage at ${{INODE_PCT}}% (>= {quota_guard_threshold_pct}%), not attempting boltz predict this pass" >> LOGS/log.$METAJOB_ID
  echo $ID 1 DEFERRED_QUOTA >> STATUSES/status.$METAJOB_ID
else
'''
            quota_guard_close = "\nfi\n"
        else:
            quota_guard_open = ""
            quota_guard_close = ""

        script_content = f'''#!/bin/bash
# A single case = one directory batch of Boltz-2 YAML files
# Generated by Boltz-2 Framework

TABLE1=$1
i1=$2

# Total number of cases:
if test -z $N_cases
  then
  N_cases=`cat "$TABLE1" | wc -l`
  fi

# Exit if case ID is out of range
if test $i1 -lt 1 -o $i1 -gt $N_cases
  then
  exit
  fi

# Extract the $i1-th line from table
LINE=`sed -n ${{i1}}p $TABLE1`

# Parse case ID and batch directory
ID=`echo "$LINE" | cut -d" " -f1`
SUBDIR=`echo "$LINE" | cut -d" " -f2-`
SUBDIR_NAME=`basename "$SUBDIR"`

# Names this worker's STATUSES, RESULTS and LOGS files: the array task
# under Slurm, or LN3DP_WORKER_ID from an executor with no scheduler.
METAJOB_ID=${{LN3DP_WORKER_ID:-${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}}}

mkdir -p LOGS RESULTS STATUSES

echo "Case $ID: Processing directory $SUBDIR"
{materialize_open}
# Defensive sweep: reclaim any cache a previous crashed attempt on this
# exact subdir left behind (see cleanup_batch_cache.py) before trying again.
# This also rescues (consolidates into RESULTS/) any case that fully
# completed before that earlier crash but never got the chance to be
# consolidated itself.
python3 {cleanup_script} \\
    --out-dir {out_dir} \\
    --subdir-name "$SUBDIR_NAME" \\
    --results-dir RESULTS \\
    --write-results-csv RESULTS/results.$METAJOB_ID.csv{container_args} \\
    --skip-stems-in "$SUBDIR" \\
    >> LOGS/log.$METAJOB_ID 2>&1
{quota_guard_open}
# Run the whole directory in one boltz invocation: checkpoint/model loading
# happens once here, not once per file.
OUTPUT=$( {{ boltz predict "$SUBDIR" --out_dir {out_dir} {boltz_extra_args}; }} 2>&1 )
STATUS=$?

# Classify a batch-level failure using the captured output (best-effort)
REASON="OK"
if [ $STATUS -ne 0 ]; then
  if grep -qiE "CUDA out of memory|CUDA error: out of memory|RuntimeError: CUDA out of memory" <<< "$OUTPUT"; then
    REASON="OOM"
  elif grep -qiE "Disk quota exceeded|OSError: \\[Errno 122\\]" <<< "$OUTPUT"; then
    REASON="DISK_QUOTA"
  elif grep -qE "^Traceback \\(most recent call last\\)" <<< "$OUTPUT"; then
    REASON="EXCEPTION"
  else
    REASON="UNKNOWN"
  fi
fi

{{
  echo "=== BATCH $ID ($SUBDIR, metajob $METAJOB_ID) ==="
  echo "$OUTPUT"
  echo "=== END BATCH $ID STATUS=$STATUS ==="
}} >> LOGS/log.$METAJOB_ID

# Consolidate every YAML file expected in this batch directory. This is
# per-file even though the boltz call above was per-directory: one bad
# ligand can make boltz skip just that file while the batch still exits 0.
N_CONSOLIDATED=0
for YAML_FILE in "$SUBDIR"/*.yaml; do
  [ -e "$YAML_FILE" ] || continue
  STEM=`basename "$YAML_FILE" .yaml`
  if python3 {consolidate_script} \\
      --out-dir {out_dir} \\
      --subdir-name "$SUBDIR_NAME" \\
      --stem "$STEM" \\
      --results-csv RESULTS/results.$METAJOB_ID.csv{container_args}
    then
    N_CONSOLIDATED=$((N_CONSOLIDATED + 1))
    else
    echo -e "$STEM\\tno_output_or_parse_error" >> RESULTS/skipped.$METAJOB_ID.log
    fi
done

# Boltz exiting 0 with nothing at all consolidated (e.g. every file in the
# batch was bad, or the whole directory was somehow empty) is really a
# failure, even though the batch's own exit code says otherwise.
if [ $STATUS -eq 0 ] && [ $N_CONSOLIDATED -eq 0 ]; then
  STATUS=1
  REASON="NO_OUTPUT"
fi

# Saving all current metajob statuses to a single file with a unique name:
echo $ID $STATUS $REASON >> STATUSES/status.$METAJOB_ID

# Final sweep: every case above already deleted its own processed/ entry as
# soon as it was consolidated, so this mainly catches lightning_logs/ and
# msa/ (always safe, unconditionally - see cleanup_batch_cache.py). Using
# the same conservative sweep here instead of a blanket "rm -rf processed/"
# matters: a case that finished its structure but hasn't had affinity
# computed yet is intentionally left alone above (consolidate_case_result
# returns 1 for it without deleting anything), and a blanket delete here
# would destroy its pre_affinity_*.npz - the one file boltz needs to finish
# that case later - turning a "not done yet" into "unrecoverable".
python3 {cleanup_script} \\
    --out-dir {out_dir} \\
    --subdir-name "$SUBDIR_NAME" \\
    --results-dir RESULTS \\
    --write-results-csv RESULTS/results.$METAJOB_ID.csv{container_args} \\
    >> LOGS/log.$METAJOB_ID 2>&1
{quota_guard_close}{materialize_close}
# Deliberately no trailing "exit $STATUS" here: task.run invokes this script
# with `source`, not as a subprocess, so an exit here would terminate
# task.run's own while loop after this one batch instead of just ending this
# case - silently turning META mode into "one batch per job" for every
# metajob (exactly what happened in production before this was caught: every
# one of 358 metajobs processed exactly one batch then stopped, regardless
# of how long that batch took). Matches meta-farm's own stock single_case.sh
# template, which also has no trailing exit for the same reason.
'''
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(script_content)

        os.chmod(output_path, 0o755)

    @staticmethod
    def create_sample_job_script(
        output_path: str,
        account: str = "YOUR_ACCOUNT_NAME",
        runtime: str = "0-00:20",
        whole_node: bool = False
    ) -> None:
        """
        Create a sample job_script.sh for SLURM job submission.
        
        Args:
            output_path: Path to write job_script.sh
            account: SLURM account name
            runtime: Job runtime (HH:MM or D-HH:MM format)
            whole_node: Use whole node scheduling (True/False)
        """
        whole_node_str = "1" if whole_node else "0"
        
        script_content = f'''#!/bin/bash

#  Replace {account} with your actual account name:
#SBATCH -A {account}

# SBATCH arguments for all jobs in this farm
#SBATCH -t {runtime}

# If WHOLE_NODE=1 in config.h, these will be automatically added:
# --nodes=1 --cpus-per-task=$NWHOLE --exclusive

# Don't change the lines below
#=====================================================================

module load meta-farm

if (($WHOLE_NODE==1))
 then
 for ((i=0; i<$SLURM_CPUS_PER_TASK; i++))
  do
  task.run &
  done
 wait

 else
 task.run

 fi
'''
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(script_content)
        
        os.chmod(output_path, 0o755)
    
    @staticmethod
    def create_config_h(
        output_path: str,
        whole_node: bool = False,
        nwhole: int = 40,
        njobs_max: int = 998
    ) -> None:
        """
        Create config.h file for meta-farm configuration.
        
        Args:
            output_path: Path to write config.h
            whole_node: Enable whole node mode
            nwhole: Cores per node (for whole node mode)
            njobs_max: Maximum number of jobs to submit
        """
        whole_node_val = "1" if whole_node else "0"
        
        content = f'''# Configuration file for Boltz-2 meta-farm

# If WHOLE_NODE=1, use whole nodes only for scheduling
WHOLE_NODE={whole_node_val}

# How many cores each node has (only if WHOLE_NODE=1)
NWHOLE={nwhole}

# Maximum number of jobs to submit
NJOBS_MAX={njobs_max}

# Minimum and maximum allowed runtimes for farm jobs (seconds):
RUNTIME_MIN=30
RUNTIME_MAX=3000000

# Case is considered to fail if runtime is shorter than this (seconds):
dt_failed=5

# The meta-job fails if first N_failed_max cases all fail:
N_failed_max=5

export WHOLE_NODE NWHOLE NJOBS_MAX RUNTIME_MIN RUNTIME_MAX dt_failed N_failed_max
'''
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(content)
