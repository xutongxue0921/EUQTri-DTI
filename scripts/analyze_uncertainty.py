#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze EUQTri-DTI uncertainty from per-sample prediction CSV files.

Input:
    predictions_euqtri_dti_seed2021.csv

Required columns:
    label
    pred
    prob
    U_E
    U_A

Optional column:
    U_total

If U_total is not available, it will be computed as:
    U_total = lambda * U_E + (1 - lambda) * U_A

Outputs:
    *_outcome_summary.csv
    *_error_detection.csv
    *_retained_accuracy_curve.csv
"""

import argparse
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


UNCERTAINTY_COLUMNS = ["U_E", "U_A", "U_total"]


def safe_float(x):
    try:
        v = float(x)
    except Exception:
        return float("nan")

    if math.isnan(v) or math.isinf(v):
        return float("nan")

    return v


def safe_auc(y_true, y_score):
    try:
        if len(set(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def safe_aupr(y_true, y_score):
    try:
        if len(set(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


def assign_outcome(label, pred):
    label = int(label)
    pred = int(pred)

    if label == 1 and pred == 1:
        return "TP"
    if label == 0 and pred == 0:
        return "TN"
    if label == 0 and pred == 1:
        return "FP"
    if label == 1 and pred == 0:
        return "FN"

    return "Unknown"


def prepare_dataframe(pred_csv, uq_lambda):
    df = pd.read_csv(pred_csv)

    required = ["label", "pred", "prob", "U_E", "U_A"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["label"] = df["label"].astype(int)
    df["pred"] = df["pred"].astype(int)
    df["prob"] = pd.to_numeric(df["prob"], errors="coerce")
    df["U_E"] = pd.to_numeric(df["U_E"], errors="coerce")
    df["U_A"] = pd.to_numeric(df["U_A"], errors="coerce")

    if "U_total" not in df.columns:
        df["U_total"] = float(uq_lambda) * df["U_E"] + (1.0 - float(uq_lambda)) * df["U_A"]
    else:
        df["U_total"] = pd.to_numeric(df["U_total"], errors="coerce")

    df["outcome"] = [
        assign_outcome(label, pred)
        for label, pred in zip(df["label"].tolist(), df["pred"].tolist())
    ]

    df["correct"] = (df["label"] == df["pred"]).astype(int)
    df["error"] = (df["label"] != df["pred"]).astype(int)

    return df


def build_outcome_summary(df):
    rows = []

    outcome_order = ["TP", "TN", "FP", "FN", "Unknown"]

    for outcome in outcome_order:
        sub = df[df["outcome"] == outcome]

        if len(sub) == 0:
            continue

        row = {
            "outcome": outcome,
            "count": int(len(sub)),
            "fraction": float(len(sub) / len(df)),
        }

        for col in UNCERTAINTY_COLUMNS:
            values = pd.to_numeric(sub[col], errors="coerce").dropna()

            row[f"{col}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{col}_median"] = float(values.median()) if len(values) else float("nan")
            row[f"{col}_min"] = float(values.min()) if len(values) else float("nan")
            row[f"{col}_max"] = float(values.max()) if len(values) else float("nan")

        rows.append(row)

    return pd.DataFrame(rows)


def build_error_detection(df):
    rows = []

    y_error = df["error"].astype(int).tolist()

    for col in UNCERTAINTY_COLUMNS:
        scores = pd.to_numeric(df[col], errors="coerce").fillna(0.0).tolist()

        rows.append(
            {
                "uncertainty_score": col,
                "error_detection_AUROC": safe_auc(y_error, scores),
                "error_detection_AUPR": safe_aupr(y_error, scores),
                "num_samples": int(len(df)),
                "num_errors": int(df["error"].sum()),
                "error_rate": float(df["error"].mean()),
            }
        )

    return pd.DataFrame(rows)


def build_retained_accuracy_curve(df):
    rows = []

    fractions = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

    for col in UNCERTAINTY_COLUMNS:
        tmp = df.copy()
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
        tmp = tmp.sort_values(col, ascending=True).reset_index(drop=True)

        n = len(tmp)

        for frac in fractions:
            k = max(1, int(round(n * frac)))
            sub = tmp.iloc[:k]

            rows.append(
                {
                    "uncertainty_score": col,
                    "retained_fraction": float(frac),
                    "retained_samples": int(k),
                    "accuracy": float(sub["correct"].mean()),
                    "error_rate": float(sub["error"].mean()),
                    "mean_uncertainty": float(sub[col].mean()),
                }
            )

    return pd.DataFrame(rows)


def build_basic_summary(df, uq_lambda):
    acc = float((df["label"] == df["pred"]).mean())

    rows = [
        {
            "num_samples": int(len(df)),
            "num_positive": int((df["label"] == 1).sum()),
            "num_negative": int((df["label"] == 0).sum()),
            "num_pred_positive": int((df["pred"] == 1).sum()),
            "num_pred_negative": int((df["pred"] == 0).sum()),
            "num_errors": int(df["error"].sum()),
            "accuracy": acc,
            "uq_lambda": float(uq_lambda),
            "mean_U_E": float(df["U_E"].mean()),
            "mean_U_A": float(df["U_A"].mean()),
            "mean_U_total": float(df["U_total"].mean()),
        }
    ]

    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze uncertainty from EUQTri-DTI prediction CSV files."
    )

    parser.add_argument(
        "--pred_csv",
        required=True,
        help="Prediction CSV generated by scripts/save_predictions.py.",
    )

    parser.add_argument(
        "--out_dir",
        default="analysis/uncertainty",
        help="Output directory. Default: analysis/uncertainty",
    )

    parser.add_argument(
        "--uq_lambda",
        type=float,
        default=0.5,
        help="Fusion weight for U_total = lambda * U_E + (1 - lambda) * U_A.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    pred_csv = Path(args.pred_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pred_csv.exists():
        raise FileNotFoundError(pred_csv)

    df = prepare_dataframe(pred_csv, uq_lambda=args.uq_lambda)

    stem = pred_csv.stem

    basic_summary = build_basic_summary(df, uq_lambda=args.uq_lambda)
    outcome_summary = build_outcome_summary(df)
    error_detection = build_error_detection(df)
    retained_curve = build_retained_accuracy_curve(df)

    basic_path = out_dir / f"{stem}_basic_summary.csv"
    outcome_path = out_dir / f"{stem}_outcome_summary.csv"
    error_path = out_dir / f"{stem}_error_detection.csv"
    retained_path = out_dir / f"{stem}_retained_accuracy_curve.csv"

    basic_summary.to_csv(basic_path, index=False, encoding="utf-8-sig")
    outcome_summary.to_csv(outcome_path, index=False, encoding="utf-8-sig")
    error_detection.to_csv(error_path, index=False, encoding="utf-8-sig")
    retained_curve.to_csv(retained_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("EUQTri-DTI uncertainty analysis")
    print("=" * 80)
    print(f"pred_csv:  {pred_csv}")
    print(f"out_dir:   {out_dir}")
    print(f"uq_lambda: {args.uq_lambda}")

    print("\nBasic summary")
    print("-" * 80)
    print(basic_summary.to_string(index=False))

    print("\nOutcome counts")
    print("-" * 80)
    print(df["outcome"].value_counts().to_string())

    print("\nError detection")
    print("-" * 80)
    print(error_detection.to_string(index=False))

    print("\nSaved:")
    print(f"  {basic_path}")
    print(f"  {outcome_path}")
    print(f"  {error_path}")
    print(f"  {retained_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())