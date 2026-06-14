#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Save per-sample predictions for EUQTri-DTI.

This script does not modify train_dti.py.
It loads the trained checkpoint, runs inference on a selected split,
and saves sample-level predictions and uncertainty scores.

Example:

python scripts/save_predictions.py \
  --csv processed/drugbank/pairs.csv \
  --split_json splits/drugbank/random_seed2021.json \
  --checkpoint results/smoke/drugbank_random_seed2021_fp32/best_euqtri_dti_seed2021.pt \
  --out_csv results/smoke/drugbank_random_seed2021_fp32/predictions_euqtri_dti_seed2021.csv \
  --split test \
  --batch_size 4 \
  --workers 0 \
  --uq_lambda 0.5
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# Make sure scripts/train_dti.py can be imported when running:
# python scripts/save_predictions.py
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from train_dti import (  # noqa: E402
    EUQTriDTI,
    compute_metrics,
    encode_seq,
    load_csv_rows,
    load_split,
    set_seed,
)


class PredictionDataset(Dataset):
    def __init__(self, rows, img_size=224, max_prot_len=1024):
        self.rows = rows
        self.img_size = int(img_size)
        self.max_prot_len = int(max_prot_len)

    def __len__(self):
        return len(self.rows)

    def _load_image(self, image_path):
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            im = im.resize((self.img_size, self.img_size))
            arr = np.asarray(im).copy()

        x = torch.from_numpy(arr).float() / 255.0
        return x.permute(2, 0, 1)

    def __getitem__(self, idx):
        (
            pair_id,
            drug_id,
            target_id,
            label,
            image_path,
            drug_point_path,
            uniprot_id,
            sequence,
            seq_len,
            drug_graph_path,
        ) = self.rows[idx]

        return {
            "pair_id": str(pair_id),
            "drug_id": str(drug_id),
            "target_id": str(target_id),
            "label": torch.as_tensor(label).float(),
            "prot_ids": encode_seq(sequence, self.max_prot_len),
            "img": self._load_image(image_path),
            "graph_path": drug_graph_path,
        }


def prediction_collate(batch):
    return {
        "pair_id": [x["pair_id"] for x in batch],
        "drug_id": [x["drug_id"] for x in batch],
        "target_id": [x["target_id"] for x in batch],
        "label": torch.stack([x["label"] for x in batch], dim=0),
        "prot_ids": torch.stack([x["prot_ids"] for x in batch], dim=0),
        "img": torch.stack([x["img"] for x in batch], dim=0),
        "graph_path": [x["graph_path"] for x in batch],
    }


def get_arg(saved_args, key, default):
    if isinstance(saved_args, dict) and key in saved_args:
        return saved_args[key]
    return default


def build_model_from_checkpoint(checkpoint, device):
    saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}

    model = EUQTriDTI(
        mode="euqtri_dti",
        dropout=float(get_arg(saved_args, "dropout", 0.1)),
        d=int(get_arg(saved_args, "d", 256)),
        g_dim=int(get_arg(saved_args, "g_dim", 128)),
        prot_layers=int(get_arg(saved_args, "prot_layers", 2)),
        prot_heads=int(get_arg(saved_args, "prot_heads", 8)),
        prot_ff=int(get_arg(saved_args, "prot_ff", 1024)),
        drug_layers=int(get_arg(saved_args, "drug_layers", 1)),
        drug_heads=int(get_arg(saved_args, "drug_heads", 8)),
        drug_ff=int(get_arg(saved_args, "drug_ff", 1024)),
        ca_heads=int(get_arg(saved_args, "ca_heads", 8)),
        ca_layers=int(get_arg(saved_args, "ca_layers", 2)),
        g_index=None,
        g_vecs=None,
    )

    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model, saved_args


@torch.no_grad()
def run_prediction(model, loader, device, use_amp=False, uq_lambda=0.5):
    y_true = []
    y_prob = []
    rows = []

    start_time = time.time()
    total_iter = len(loader)

    for step, batch in enumerate(loader, start=1):
        if step == 1 or step % 50 == 0 or step == total_iter:
            elapsed = (time.time() - start_time) / 60.0
            print(f"[PRED] iter {step}/{total_iter} elapsed={elapsed:.1f}m", flush=True)

        batch["label"] = batch["label"].to(device, non_blocking=True)
        batch["prot_ids"] = batch["prot_ids"].to(device, non_blocking=True)
        batch["img"] = batch["img"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
            output = model(batch)

            if isinstance(output, tuple):
                alpha = output[0]
            else:
                alpha = output

            strength = alpha.sum(dim=-1, keepdim=True)
            prob_all = alpha / strength

            prob_pos = prob_all[:, 1]
            pred = (prob_pos >= 0.5).long()

            num_classes = alpha.size(-1)

            # U_E = K / S
            u_e = num_classes / strength.squeeze(-1)

            # U_A = -sum p log p
            u_a = -torch.sum(prob_all * torch.log(prob_all + 1e-10), dim=-1)

            # U_total = lambda * U_E + (1 - lambda) * U_A
            u_total = float(uq_lambda) * u_e + (1.0 - float(uq_lambda)) * u_a

        labels = batch["label"].detach().cpu().tolist()
        probs = prob_pos.detach().cpu().tolist()
        preds = pred.detach().cpu().tolist()
        ue_values = u_e.detach().cpu().tolist()
        ua_values = u_a.detach().cpu().tolist()
        ut_values = u_total.detach().cpu().tolist()

        for i in range(len(labels)):
            label = 1 if labels[i] >= 0.5 else 0
            prob = float(probs[i])
            pred_label = int(preds[i])

            y_true.append(label)
            y_prob.append(prob)

            rows.append(
                {
                    "pair_id": batch["pair_id"][i],
                    "drug_id": batch["drug_id"][i],
                    "target_id": batch["target_id"][i],
                    "label": label,
                    "prob": prob,
                    "pred": pred_label,
                    "U_E": float(ue_values[i]),
                    "U_A": float(ua_values[i]),
                    "U_total": float(ut_values[i]),
                }
            )

    metrics = compute_metrics(y_true, y_prob)

    if rows:
        metrics["Mean_Uncertainty"] = sum(x["U_E"] for x in rows) / len(rows)
        metrics["Mean_Entropy"] = sum(x["U_A"] for x in rows) / len(rows)
        metrics["Mean_Utotal"] = sum(x["U_total"] for x in rows) / len(rows)

    metrics["uq_lambda"] = float(uq_lambda)

    return rows, metrics


def write_prediction_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "pair_id",
        "drug_id",
        "target_id",
        "label",
        "prob",
        "pred",
        "U_E",
        "U_A",
        "U_total",
    ]

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Save EUQTri-DTI per-sample predictions.")

    parser.add_argument("--csv", required=True, help="Path to processed pairs.csv.")
    parser.add_argument("--split_json", required=True, help="Path to split JSON.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint.")
    parser.add_argument("--out_csv", required=True, help="Output prediction CSV.")

    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test"],
        help="Which split to predict. Default: test.",
    )

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--max_prot_len", type=int, default=1024)

    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")

    parser.add_argument(
        "--uq_lambda",
        type=float,
        default=0.5,
        help="Fusion weight for U_total = lambda * U_E + (1 - lambda) * U_A.",
    )

    parser.add_argument(
        "--out_metrics",
        default="",
        help="Optional output JSON file for metrics.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    print("=" * 80)
    print("EUQTri-DTI prediction saver")
    print("=" * 80)
    print(f"csv:        {args.csv}")
    print(f"split_json: {args.split_json}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"split:      {args.split}")
    print(f"out_csv:    {args.out_csv}")
    print(f"device:     {device}")
    print(f"amp:        {use_amp}")
    print(f"uq_lambda:  {args.uq_lambda}")

    all_rows = load_csv_rows(args.csv)
    train_rows, val_rows, test_rows = load_split(args.split_json, all_rows)

    if args.split == "train":
        selected_rows = train_rows
    elif args.split == "val":
        selected_rows = val_rows
    else:
        selected_rows = test_rows

    print(f"[BOOT] selected rows: {len(selected_rows)}", flush=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model, saved_args = build_model_from_checkpoint(checkpoint, device)

    img_size = int(get_arg(saved_args, "img_size", args.img_size))
    max_prot_len = int(get_arg(saved_args, "max_prot_len", args.max_prot_len))

    dataset = PredictionDataset(
        selected_rows,
        img_size=img_size,
        max_prot_len=max_prot_len,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=prediction_collate,
    )

    pred_rows, metrics = run_prediction(
        model=model,
        loader=loader,
        device=device,
        use_amp=use_amp,
        uq_lambda=args.uq_lambda,
    )

    write_prediction_csv(args.out_csv, pred_rows)
    print(f"saved: {args.out_csv}", flush=True)

    if args.out_metrics:
        out_metrics = Path(args.out_metrics)
        out_metrics.parent.mkdir(parents=True, exist_ok=True)

        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        print(f"saved: {out_metrics}", flush=True)

    print("\nMetrics")
    print("-" * 80)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())