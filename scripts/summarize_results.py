#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Summarize EUQTri-DTI training results across multiple random seeds.

Example input files:
    results/drugbank_random_seed2021/metrics_euqtri_dti_seed2021.json
    results/drugbank_random_seed2022/metrics_euqtri_dti_seed2022.json

Outputs:
    analysis/all_runs.csv
    analysis/summary_results.csv
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_METRICS = [
    "ACC",
    "Prec",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC",
    "Mean_Uncertainty",
    "Mean_Entropy",
]


def safe_float(x):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def parse_seed_from_text(text):
    matches = re.findall(r"seed(\d+)", text)
    if not matches:
        return None
    return int(matches[-1])


def infer_experiment_name(metric_path, results_root):
    """
    Example:
        results/drugbank_random_seed2021/metrics_euqtri_dti_seed2021.json
        -> drugbank_random

        results/drugbank_drug_coldstart_seed2021/metrics_euqtri_dti_seed2021.json
        -> drugbank_drug_coldstart
    """
    try:
        rel_parent = metric_path.parent.relative_to(results_root)
        parent_name = str(rel_parent).replace("\\", "/")
    except Exception:
        parent_name = metric_path.parent.name

    deepest = metric_path.parent.name
    exp = re.sub(r"_?seed\d+$", "", deepest)

    if exp == "" or re.fullmatch(r"seed\d+", deepest):
        exp = metric_path.parent.parent.name

    exp = re.sub(r"_?seed\d+$", "", exp)

    if exp.strip() == "":
        exp = parent_name

    return exp


def read_metric_json(metric_path, results_root, metrics):
    try:
        with open(metric_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to read {metric_path}: {e}")
        return None

    if not isinstance(data, dict):
        print(f"[WARN] Skip non-dict JSON: {metric_path}")
        return None

    test = data.get("test", data)
    if not isinstance(test, dict):
        print(f"[WARN] Skip JSON without test metrics: {metric_path}")
        return None

    seed = parse_seed_from_text(str(metric_path))
    experiment = infer_experiment_name(metric_path, results_root)

    row = {
        "experiment": experiment,
        "seed": seed if seed is not None else "",
        "result_dir": str(metric_path.parent),
        "metric_file": str(metric_path),
        "best_val_auc": safe_float(data.get("best_val_auc")),
    }

    for m in metrics:
        row[m] = safe_float(test.get(m))

    return row


def mean_std(values):
    vals = [v for v in values if v is not None]
    n = len(vals)

    if n == 0:
        return None, None, 0

    mean = sum(vals) / n

    if n == 1:
        return mean, 0.0, n

    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    std = math.sqrt(var)

    return mean, std, n


def fmt_value(x, digits=8):
    if x is None:
        return ""
    return f"{x:.{digits}f}"


def fmt_mean_std(mean, std, digits=4):
    if mean is None:
        return ""
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            out = {}
            for k in fieldnames:
                v = row.get(k, "")
                if isinstance(v, float):
                    out[k] = fmt_value(v)
                elif v is None:
                    out[k] = ""
                else:
                    out[k] = v
            writer.writerow(out)


def summarize_rows(rows, metrics):
    grouped = defaultdict(list)

    for row in rows:
        grouped[str(row["experiment"])].append(row)

    summary_rows = []

    for exp in sorted(grouped.keys()):
        group = grouped[exp]
        seeds = sorted(
            [int(r["seed"]) for r in group if str(r.get("seed", "")).isdigit()]
        )

        out = {
            "experiment": exp,
            "n_runs": len(group),
            "seeds": " ".join(str(s) for s in seeds),
        }

        best_val_values = [safe_float(r.get("best_val_auc")) for r in group]
        mean, std, _ = mean_std(best_val_values)
        out["best_val_auc"] = fmt_mean_std(mean, std)
        out["best_val_auc_mean"] = mean
        out["best_val_auc_std"] = std

        for m in metrics:
            vals = [safe_float(r.get(m)) for r in group]
            mean, std, _ = mean_std(vals)
            out[m] = fmt_mean_std(mean, std)
            out[f"{m}_mean"] = mean
            out[f"{m}_std"] = std

        summary_rows.append(out)

    return summary_rows


def print_summary(summary_rows, metrics):
    if not summary_rows:
        print("No summary rows.")
        return

    display_metrics = ["ROC_AUC", "PR_AUC", "ACC", "F1"]
    display_metrics = [m for m in display_metrics if m in metrics]

    print("\nSummary")
    print("=" * 80)

    for row in summary_rows:
        print(f"\n[{row['experiment']}] n_runs={row['n_runs']} seeds={row['seeds']}")
        print(f"  best_val_auc: {row.get('best_val_auc', '')}")

        for m in display_metrics:
            print(f"  {m:<8}: {row.get(m, '')}")

        for m in ["Mean_Uncertainty", "Mean_Entropy"]:
            if m in metrics:
                print(f"  {m:<16}: {row.get(m, '')}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize EUQTri-DTI metric JSON files across random seeds."
    )

    parser.add_argument(
        "--results-root",
        default="results",
        help="Root directory containing training output folders. Default: results",
    )

    parser.add_argument(
        "--out-dir",
        default="analysis",
        help="Directory to save summary CSV files. Default: analysis",
    )

    parser.add_argument(
        "--pattern",
        default="metrics_*_seed*.json",
        help="Metric JSON filename pattern. Default: metrics_*_seed*.json",
    )

    parser.add_argument(
        "--metrics",
        nargs="*",
        default=DEFAULT_METRICS,
        help="Metric keys to summarize.",
    )

    parser.add_argument(
        "--experiment",
        default="",
        help="Optional substring filter for experiment names.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    metrics = list(args.metrics)

    if not results_root.exists():
        raise FileNotFoundError(f"results root not found: {results_root}")

    metric_files = sorted(results_root.rglob(args.pattern))

    if args.experiment.strip():
        key = args.experiment.strip().lower()
        metric_files = [p for p in metric_files if key in str(p).lower()]

    print("=" * 80)
    print("EUQTri-DTI result summarizer")
    print("=" * 80)
    print(f"results_root: {results_root}")
    print(f"out_dir:      {out_dir}")
    print(f"pattern:      {args.pattern}")
    print(f"metrics:      {', '.join(metrics)}")
    print(f"files found:  {len(metric_files)}")

    rows = []

    for p in metric_files:
        row = read_metric_json(p, results_root=results_root, metrics=metrics)
        if row is not None:
            rows.append(row)

    if not rows:
        print("No valid metric JSON files were found.")
        return 1

    rows = sorted(
        rows,
        key=lambda r: (
            str(r.get("experiment", "")),
            int(r["seed"]) if str(r.get("seed", "")).isdigit() else 10**9,
        ),
    )

    all_run_fields = [
        "experiment",
        "seed",
        "result_dir",
        "metric_file",
        "best_val_auc",
    ] + metrics

    all_runs_path = out_dir / "all_runs.csv"
    write_csv(all_runs_path, rows, all_run_fields)

    summary_rows = summarize_rows(rows, metrics)

    summary_fields = [
        "experiment",
        "n_runs",
        "seeds",
        "best_val_auc",
        "best_val_auc_mean",
        "best_val_auc_std",
    ]

    for m in metrics:
        summary_fields.extend([m, f"{m}_mean", f"{m}_std"])

    summary_path = out_dir / "summary_results.csv"
    write_csv(summary_path, summary_rows, summary_fields)

    print_summary(summary_rows, metrics)

    print("\nSaved:")
    print(f"  {all_runs_path}")
    print(f"  {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())