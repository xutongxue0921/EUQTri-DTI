from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"

DATASETS = ["davis", "kiba", "drugbank"]


def check_duplicates(dataset):
    print("=" * 100)
    print(f"检查重复 pair: {dataset}")

    path = PROCESSED_DIR / dataset / "pairs.csv"
    df = pd.read_csv(path)

    dup_mask = df.duplicated(subset=["drug_id", "target_id"], keep=False)
    dup_df = df[dup_mask].copy()

    print(f"总行数: {len(df)}")
    print(f"重复 pair 涉及行数: {len(dup_df)}")
    print(f"重复 pair 数量: {dup_df[['drug_id', 'target_id']].drop_duplicates().shape[0]}")

    if len(dup_df) == 0:
        print("✅ 没有重复 drug-target pair")
        return

    # 检查同一个 drug-target pair 是否出现不同 label
    label_nunique = (
        dup_df.groupby(["drug_id", "target_id"])["label"]
        .nunique()
        .reset_index(name="label_nunique")
    )

    conflict = label_nunique[label_nunique["label_nunique"] > 1]

    print(f"label 冲突 pair 数量: {len(conflict)}")

    if len(conflict) > 0:
        print("❌ 存在同一 drug-target pair 对应不同 label，需要删除这些冲突 pair")
        print(conflict.head(20))
    else:
        print("✅ 重复 pair 的 label 一致，可以安全去重，保留第一条")

    # 保存重复样本方便查看
    out_path = PROCESSED_DIR / dataset / "duplicate_pairs.csv"
    dup_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"重复样本已保存: {out_path}")

    print("\n重复样本前 10 行:")
    print(dup_df.head(10))


def main():
    for dataset in DATASETS:
        check_duplicates(dataset)


if __name__ == "__main__":
    main()