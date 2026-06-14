import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"

DATASETS = ["davis", "kiba", "drugbank"]


def build_images_for_dataset(dataset_name, img_size=224, overwrite=False):
    pair_path = PROCESSED_DIR / dataset_name / "pairs.csv"

    if not pair_path.exists():
        raise FileNotFoundError(f"找不到 pairs.csv: {pair_path}")

    df = pd.read_csv(pair_path)

    image_dir = PROCESSED_DIR / dataset_name / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    # 一个 drug 只生成一次图像
    drug_df = (
        df[["drug_id", "smiles", "image_path"]]
        .drop_duplicates(subset=["drug_id"])
        .reset_index(drop=True)
    )

    print("=" * 100)
    print(f"数据集: {dataset_name}")
    print(f"unique drugs: {len(drug_df)}")
    print(f"image_dir: {image_dir}")

    success = 0
    skipped = 0
    failed = []

    for i, row in drug_df.iterrows():
        drug_id = str(row["drug_id"])
        smiles = str(row["smiles"])
        image_path = Path(str(row["image_path"]))

        image_path.parent.mkdir(parents=True, exist_ok=True)

        if image_path.exists() and not overwrite:
            skipped += 1
            continue

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            failed.append({
                "drug_id": drug_id,
                "smiles": smiles,
                "reason": "MolFromSmiles failed"
            })
            continue

        try:
            Chem.rdDepictor.Compute2DCoords(mol)
            img = Draw.MolToImage(mol, size=(img_size, img_size))
            img.save(str(image_path))
            success += 1
        except Exception as e:
            failed.append({
                "drug_id": drug_id,
                "smiles": smiles,
                "reason": str(e)
            })

        if (i + 1) % 500 == 0:
            print(
                f"[{dataset_name}] {i + 1}/{len(drug_df)} "
                f"success={success} skipped={skipped} failed={len(failed)}",
                flush=True
            )

    failed_path = PROCESSED_DIR / dataset_name / "image_failed.csv"
    pd.DataFrame(failed).to_csv(failed_path, index=False, encoding="utf-8-sig")

    print(f"[{dataset_name}] done")
    print(f"success: {success}")
    print(f"skipped: {skipped}")
    print(f"failed: {len(failed)}")
    print(f"failed file: {failed_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all"] + DATASETS,
        help="选择数据集"
    )
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = DATASETS
    else:
        datasets = [args.dataset]

    for dataset_name in datasets:
        build_images_for_dataset(
            dataset_name=dataset_name,
            img_size=args.img_size,
            overwrite=args.overwrite
        )


if __name__ == "__main__":
    main()