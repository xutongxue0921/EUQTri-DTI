import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"


def safe_name(x):
    x = str(x)
    x = re.sub(r"[^A-Za-z0-9_.-]+", "_", x)
    return x


def atom_features(atom):
    hybrid_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
        Chem.rdchem.HybridizationType.SP3D: 3,
        Chem.rdchem.HybridizationType.SP3D2: 4,
    }

    return [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        hybrid_map.get(atom.GetHybridization(), 5),
        atom.GetTotalNumHs(),
    ]


def build_edge_index_conn(mol):
    edges = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges.append([i, j])
        edges.append([j, i])

    if len(edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def build_edge_index_dist(pos, threshold=5.0):
    coords = pos.numpy()
    n = coords.shape[0]

    edges = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = np.linalg.norm(coords[i] - coords[j])
            if d <= threshold:
                edges.append([i, j])

    if len(edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def try_embed_3d(mol, seed=2026):
    """
    多策略尝试 3D embedding。
    成功返回 True，失败返回 False。
    """
    strategies = []

    # strategy 1: ETKDGv3 normal
    p1 = AllChem.ETKDGv3()
    p1.randomSeed = seed
    strategies.append(p1)

    # strategy 2: ETKDGv3 + random coords
    p2 = AllChem.ETKDGv3()
    p2.randomSeed = seed
    p2.useRandomCoords = True
    strategies.append(p2)

    # strategy 3: ETKDGv3 + more attempts
    p3 = AllChem.ETKDGv3()
    p3.randomSeed = seed
    p3.useRandomCoords = True
    try:
        p3.maxAttempts = 1000
    except Exception:
        pass
    strategies.append(p3)

    for params in strategies:
        try:
            status = AllChem.EmbedMolecule(mol, params)
            if status == 0:
                try:
                    mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
                    if mmff_props is not None:
                        AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94", maxIters=200)
                    else:
                        AllChem.UFFOptimizeMolecule(mol, maxIters=200)
                except Exception:
                    try:
                        AllChem.UFFOptimizeMolecule(mol, maxIters=200)
                    except Exception:
                        pass
                return True
        except Exception:
            continue

    # 最后再试旧接口
    try:
        status = AllChem.EmbedMolecule(
            mol,
            maxAttempts=1000,
            useRandomCoords=True,
            randomSeed=seed
        )
        if status == 0:
            try:
                AllChem.UFFOptimizeMolecule(mol, maxIters=200)
            except Exception:
                pass
            return True
    except Exception:
        pass

    return False


def graph_from_smiles_robust(smiles, dist_threshold=5.0, seed=2026):
    mol0 = Chem.MolFromSmiles(smiles)
    if mol0 is None:
        raise ValueError("MolFromSmiles failed")

    mol = Chem.AddHs(mol0)
    has_3d = try_embed_3d(mol, seed=seed)

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edge_index_conn = build_edge_index_conn(mol)

    if has_3d:
        conf = mol.GetConformer()
        pos = []
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            pos.append([p.x, p.y, p.z])
        pos = torch.tensor(pos, dtype=torch.float)
        edge_index_dist = build_edge_index_dist(pos, threshold=dist_threshold)
        graph_type = "3d"
    else:
        # fallback：生成 2D 坐标，z=0；距离边退化为 connectivity 边
        mol2d = Chem.Mol(mol)
        AllChem.Compute2DCoords(mol2d)

        conf = mol2d.GetConformer()
        pos = []
        for i in range(mol2d.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            pos.append([p.x, p.y, 0.0])
        pos = torch.tensor(pos, dtype=torch.float)

        edge_index_dist = edge_index_conn.clone()
        graph_type = "fallback_connectivity"

    return {
        "x": x,
        "pos": pos,
        "edge_index_conn": edge_index_conn,
        "edge_index_dist": edge_index_dist,
        "num_nodes": mol.GetNumAtoms(),
        "graph_type": graph_type,
    }


def fix_failed_graphs(dataset):
    failed_path = PROCESSED_DIR / dataset / "graph_failed.csv"
    graph_dir = PROCESSED_DIR / dataset / "graphs"

    if not failed_path.exists():
        raise FileNotFoundError(f"找不到失败记录: {failed_path}")

    failed_df = pd.read_csv(failed_path)

    if len(failed_df) == 0:
        print(f"[{dataset}] 没有失败 graph 需要修复")
        return

    print("=" * 100)
    print(f"修复数据集: {dataset}")
    print(f"failed records: {len(failed_df)}")

    repair_rows = []

    for i, row in failed_df.iterrows():
        drug_id = str(row["drug_id"])
        smiles = str(row["smiles"])

        graph_path = graph_dir / f"{safe_name(drug_id)}.pt"

        try:
            graph_data = graph_from_smiles_robust(smiles)
            graph_data["drug_id"] = drug_id
            graph_data["smiles"] = smiles
            torch.save(graph_data, str(graph_path))

            repair_rows.append({
                "drug_id": drug_id,
                "status": "success",
                "graph_type": graph_data.get("graph_type", "unknown"),
                "path": str(graph_path),
                "reason": "",
            })

            print(f"[OK] {drug_id} -> {graph_data.get('graph_type')}")

        except Exception as e:
            repair_rows.append({
                "drug_id": drug_id,
                "status": "failed",
                "graph_type": "",
                "path": str(graph_path),
                "reason": str(e),
            })

            print(f"[FAILED] {drug_id}: {e}")

    out_path = PROCESSED_DIR / dataset / "graph_repair_report.csv"
    pd.DataFrame(repair_rows).to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"修复报告已保存: {out_path}")
    print(pd.DataFrame(repair_rows)["status"].value_counts())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["davis", "kiba", "drugbank"])
    args = parser.parse_args()

    fix_failed_graphs(args.dataset)


if __name__ == "__main__":
    main()