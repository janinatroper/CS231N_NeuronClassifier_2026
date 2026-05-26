# -*- coding: utf-8 -*-
"""
analysis/run_all.py — Run all post-hoc analysis and plotting in one command.

Runs:
  1. plot_cv_from_log.py   — fold-overlaid training curves from SLURM log
  2. plot_per_class.py     — per-class P/R/F1 table + plots across all models
  3. plot_delta_f1.py      — delta F1 (shape+pos vs shape_only) per class
  4. plot_stats_analysis.py — paired t-test, Shapiro-Wilk, Levene, bootstrap CI

Usage:
    python analysis/run_all.py \\
        --results-dir ~/Desktop/shape_pos_5CV_40epochs \\
        --log ~/Desktop/shape_pos_5CV_40epochs/np_syn_cv_JOBID.log

    # Auto-detect log inside results dir (if only one .log file present):
    python analysis/run_all.py --results-dir ~/Desktop/shape_pos_5CV_40epochs
"""
import argparse
import os
import subprocess
import sys

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))


def run(script, extra_args):
    """Run a script in the analysis/ folder, passing extra_args."""
    cmd = [sys.executable, os.path.join(ANALYSIS_DIR, script)] + extra_args
    print(f"\n{'='*65}")
    print(f"  Running: {script}")
    print(f"{'='*65}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[warn] {script} exited with code {result.returncode}")


def find_log(results_dir):
    """Auto-detect a single .log file inside results_dir."""
    logs = [f for f in os.listdir(results_dir) if f.endswith('.log')]
    if len(logs) == 1:
        return os.path.join(results_dir, logs[0])
    if len(logs) > 1:
        print(f"[warn] Multiple log files found in {results_dir}:")
        for l in logs:
            print(f"       {l}")
        print("       Pass --log explicitly to choose one.")
    return None


def main():
    p = argparse.ArgumentParser(
        description="Run all NeuronClassifier analysis scripts in sequence.")
    p.add_argument('--results-dir', required=True,
                   help='Folder containing *_test_metrics.txt and other training outputs')
    p.add_argument('--log', default=None,
                   help='SLURM log file (auto-detected if only one .log in results-dir)')
    p.add_argument('--skip-stats', action='store_true',
                   help='Skip statistical tests (if scipy not installed)')
    args = p.parse_args()

    results_dir = os.path.expanduser(args.results_dir)
    if not os.path.isdir(results_dir):
        print(f"[ERROR] results-dir not found: {results_dir}")
        sys.exit(1)

    log_path = args.log or find_log(results_dir)

    print(f"\nNeuronClassifier Analysis Suite")
    print(f"Results dir : {results_dir}")
    print(f"Log file    : {log_path or '(not provided — skipping log-based plots)'}")

    # 1. CV fold curves (needs log file)
    if log_path and os.path.exists(log_path):
        run('plot_cv_from_log.py', [log_path, '--out-dir', results_dir])
    else:
        print("\n[skip] plot_cv_from_log.py — no log file.")

    # 2. Per-class P/R/F1 table + plots
    run('plot_per_class.py', ['--results-dir', results_dir])

    # 3. Delta F1
    run('plot_delta_f1.py', ['--results-dir', results_dir])

    # 4. Statistical tests + bootstrap CI
    if not args.skip_stats:
        stat_args = ['--results-dir', results_dir]
        if log_path and os.path.exists(log_path):
            stat_args += ['--log', log_path]
        run('plot_stats_analysis.py', stat_args)

    print(f"\n{'='*65}")
    print(f"  All outputs saved to: {results_dir}")
    print(f"{'='*65}\n")


if __name__ == '__main__':
    main()
