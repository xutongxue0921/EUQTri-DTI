import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"

DATASETS = ["davis", "kiba", "drugbank"]


def atom_features(atom):
    """
    简单原子特征：
    [atomic_num, degree, formal_charge, aromatic, hybridization, total_num_Hs]
    """
    hybrid_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
        Chem.rdchem.HybridizationType.SP3D: 3,
        Chem.rdchem.HybridizationType.SP3D2: 4,
    }

    feat = [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        hybrid_map.get(atom.GetHybridization(), 5),
        atom.GetTotalNumHs(),
    ]
    return feat


def mol_to_3d_graph(smiles, dist_threshold=5.0, random_seed=2026):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("MolFromSmiles failed")

    mol = Chem.AddHs(mol)

    # 3D 构象
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    status = AllChem.EmbedMolecule(mol, params)

    if status != 0:
        raise ValueError("3D embedding failed")

    # 尝试 MMFF，失败再 UFF
    try:
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        if mmff_props is not None:
            AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94")
        else:
            AllChem.UFFOptimizeMolecule(mol)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol)

    conf = mol.GetConformer()
    num_atoms = mol.GetNumAtoms()

    # 节点特征
    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)

    # 3D 坐标
    pos = []
    for i in range(num_atoms):
        p = conf.GetAtomPosition(i)
        pos.append([p.x, p.y, p.z])
    pos = torch.tensor(pos, dtype=torch.float)

    # 化学键连接边（双向）
    conn_edges = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        conn_edges.append([i, j])
        conn_edges.append([j, i])

    if len(conn_edges) == 0:
        edge_index_conn = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index_conn = torch.tensor(conn_edges, dtype=torch.long).t().contiguous()

    # 距离边（双向，去掉 self-loop）
    coords = pos.numpy()
    dist_edges = []
    for i in range(num_atoms):
        for j in range(num_atoms):
            if i == j:
                continue
            d = np.linalg.norm(coords[i] - coords[j])
            if d <= dist_threshold:
                dist_edges.append([i, j])

    if len(dist_edges) == 0:
        edge_index_dist = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index_dist = torch.tensor(dist_edges, dtype=torch.long).t().contiguous()

    data = {
        "x": x,
        "pos": pos,
        "edge_index_conn": edge_index_conn,
        "edge_index_dist": edge_index_dist,
        "num_nodes": num_atoms,
    }
    return data


def build_graphs_for_dataset(dataset_name, dist_threshold=5.0, overwrite=False):
    pair_path = PROCESSED_DIR / dataset_name / "pairs.csv"
    if not pair_path.exists():
        raise FileNotFoundError(f"找不到 pairs.csv: {pair_path}")

    df = pd.read_csv(pair_path)

    graph_dir = PROCESSED_DIR / dataset_name / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)

    # 一个 drug 只生成一次 graph
    drug_df = (
        df[["drug_id", "smiles", "drug_graph_path"]]
        .drop_duplicates(subset=["drug_id"])
        .reset_index(drop=True)
    )

    print("=" * 100)
    print(f"数据集: {dataset_name}")
    print(f"unique drugs: {len(drug_df)}")
    print(f"graph_dir: {graph_dir}")

    success = 0
    skipped = 0
    failed = []

    for i, row in drug_df.iterrows():
        drug_id = str(row["drug_id"])
        smiles = str(row["smiles"])
        graph_path = Path(str(row["drug_graph_path"]))
        graph_path.parent.mkdir(parents=True, exist_ok=True)

        if graph_path.exists() and not overwrite:
            skipped += 1
            continue

        try:
            graph_data = mol_to_3d_graph(smiles, dist_threshold=dist_threshold)
            graph_data["drug_id"] = drug_id
            graph_data["smiles"] = smiles
            torch.save(graph_data, str(graph_path))
            success += 1
        except Exception as e:
            failed.append({
                "drug_id": drug_id,
                "smiles": smiles,
                "reason": str(e),
            })

        if (i + 1) % 200 == 0:
            print(
                f"[{dataset_name}] {i + 1}/{len(drug_df)} "
                f"success={success} skipped={skipped} failed={len(failed)}",
                flush=True
            )

    failed_path = PROCESSED_DIR / dataset_name / "graph_failed.csv"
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
    parser.add_argument("--dist_threshold", type=float, default=5.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = DATASETS
    else:
        datasets = [args.dataset]

    for dataset_name in datasets:
        build_graphs_for_dataset(
            dataset_name=dataset_name,
            dist_threshold=args.dist_threshold,
            overwrite=args.overwrite
        )


if __name__ == "__main__":
    main()