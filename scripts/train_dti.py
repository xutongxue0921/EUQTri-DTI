#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import contextlib
import torch.utils.data.dataloader as dl

dl.record_function = lambda *args, **kwargs: contextlib.nullcontext()

import os

os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCHINDUCTOR_DISABLE"] = "1"

import os, json, time, random, argparse
from functools import lru_cache
from collections import OrderedDict

import numpy as np
import torch

# ---- builtins_sanity_for_sympy (fix: builtins polluted -> sympy import crash via torch._dynamo) ----
import builtins as _bi

if not callable(getattr(_bi, "all", None)):
    def _all(iterable):
        for x in iterable:
            if not x:
                return False
        return True


    _bi.all = _all

if not callable(getattr(_bi, "map", None)):
    def _map(func, *iters):
        for args in zip(*iters):
            yield func(*args)


    _bi.map = _map

if not callable(getattr(_bi, "issubclass", None)):
    def _issubclass(cls, class_or_tuple):
        if isinstance(class_or_tuple, tuple):
            return any(_issubclass(cls, c) for c in class_or_tuple)
        try:
            return isinstance(cls, type) and isinstance(class_or_tuple, type) and (class_or_tuple in cls.mro())
        except Exception:
            return False


    _bi.issubclass = _issubclass
# -------------------------------------------------------------------------

import builtins
import builtins
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image


# =====================
# utils
# =====================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def load_csv_rows(csv_path):
    """
    返回 10 列 tuple:
    (pair_id, drug_id, target_id, label, image_path,
     drug_point_path, uniprot_id, sequence, seq_len, drug_graph_path)
    """
    import csv
    import builtins as _b
    _str = _b.str
    _int = _b.int
    _float = _b.float

    rows = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        header = [_str(h).strip() if h is not None else "" for h in header]
        col2i = {c: i for i, c in enumerate(header)}

        def getv(row, key, default=""):
            idx = (col2i[key] if (key in col2i) else None)
            if idx is None:
                return default
            if not isinstance(idx, int):
                try:
                    idx = _int(idx)
                except Exception:
                    return default
            if idx < 0 or idx >= _b.len(row):
                return default
            v = row[idx]
            return (_str(v).strip() if v is not None else default)

        for row in r:
            pair_id = getv(row, "pair_id")
            drug_id = getv(row, "drug_id")
            target_id = getv(row, "target_id")

            lab = getv(row, "label", "0")
            try:
                label = _int(_float(lab)) if lab != "" else 0
            except Exception:
                label = 0
            if label not in (0, 1):
                raise ValueError(f"label must be 0/1, got {label} (raw={lab!r})")

            image_path = getv(row, "image_path")
            drug_point_path = getv(row, "drug_point_path")
            uniprot_id = getv(row, "uniprot_id")
            sequence = getv(row, "sequence")

            sl = getv(row, "seq_len", "0")
            try:
                seq_len = _int(_float(sl)) if sl != "" else 0
            except Exception:
                seq_len = 0

            drug_graph_path = getv(row, "drug_graph_path")

            rows.append((pair_id, drug_id, target_id, label,
                         image_path, drug_point_path,
                         uniprot_id, sequence, seq_len,
                         drug_graph_path))
    return rows


def load_split(split_json: str, rows):
    if not split_json or not os.path.exists(split_json):
        raise FileNotFoundError(split_json)

    sp = json.load(open(split_json, "r", encoding="utf-8"))
    for k in ("train", "val", "test"):
        if k not in sp:
            raise ValueError(f"split_json must have train/val/test. got={list(sp.keys())}")

    tr, va, te = sp["train"], sp["val"], sp["test"]
    if not tr or not va or not te:
        raise ValueError("split_json train/val/test must be non-empty.")

    def _is_index_list(lst):
        x = lst[0]
        return isinstance(x, int) or (isinstance(x, str) and x.strip().isdigit())

    if _is_index_list(tr):
        def pick(idxs):
            out = []
            for i in idxs:
                i = builtins.int(i)
                if 0 <= i < builtins.len(rows):
                    out.append(rows[i])
            return out

        return pick(tr), pick(va), pick(te)

    pid2row = {r[0]: r for r in rows}

    def pick(pids):
        out = []
        for pid in pids:
            pid = builtins.str(pid)
            if pid in pid2row:
                out.append(pid2row[pid])
        return out

    tr2, va2, te2 = pick(tr), pick(va), pick(te)
    if min(builtins.len(tr2), builtins.len(va2), builtins.len(te2)) == 0:
        raise ValueError("After mapping pair_id, some split became empty. Check split_json vs CSV pair_id.")
    return tr2, va2, te2


# =====================
# protein tokenizer
# =====================
AA = "ACDEFGHIKLMNPQRSTVWY"
AA2I = {a: i + 1 for i, a in enumerate(AA)}  # 0=PAD
UNK = builtins.len(AA2I) + 1


def encode_seq(seq: str, max_len: int):
    """Robust tokenizer: always returns int64 tensor of shape (max_len,)."""
    # cast max_len safely
    try:
        if torch.is_tensor(max_len):
            max_len = int(max_len.item())
        else:
            max_len = int(max_len)
    except Exception:
        max_len = 1024
    if max_len is None or max_len < 0:
        max_len = 0

    s = (str(seq) if seq is not None else "").strip().upper()
    if max_len == 0:
        return torch.zeros((0,), dtype=torch.int64)

    s = s[:max_len]

    # self-heal AA2I/UNK if polluted
    global AA2I, UNK
    try:
        bad = (not isinstance(AA2I, dict)) or (len(AA2I) > 0 and not isinstance(next(iter(AA2I.values())), int))
    except Exception:
        bad = True
    if bad:
        AA2I = {a: i + 1 for i, a in enumerate(AA)}  # 0=PAD
        UNK = len(AA2I) + 1

    get = AA2I.get
    try:
        unk = int(UNK)
    except Exception:
        unk = len(AA2I) + 1

    ids = torch.zeros((max_len,), dtype=torch.int64)
    for idx, ch in enumerate(s):
        v = get(ch, unk)
        # force int (handles weird pollution like '21' or 'UNK')
        if not isinstance(v, int):
            try:
                v = int(v)
            except Exception:
                v = unk
        ids[idx] = v
    return ids


class ProteinTransformerTokens(nn.Module):
    def __init__(self, vocab=UNK + 1, d=256, n_layers=2, n_heads=8, ff=1024, dropout=0.1, max_len=4096):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=ff,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):  # (B,L)
        pad_mask = (ids == 0)  # True means ignore
        B, L = ids.shape
        if L > self.pos.num_embeddings:
            raise ValueError(f"Protein seq_len={L} exceeds max_len={self.pos.num_embeddings}. Increase max_len.")
        pos_ids = torch.arange(L, device=ids.device).unsqueeze(0).expand(B, L)
        x = self.emb(ids) + self.pos(pos_ids)
        x = self.drop(x)
        x = self.enc(x, src_key_padding_mask=pad_mask)  # (B,L,d)
        x = self.ln(x)
        return x, pad_mask  # tokens, padding mask


def masked_mean(tokens, pad_mask):
    # tokens: (B,L,d) ; pad_mask: (B,L) True=PAD
    mask = (~pad_mask).float().unsqueeze(-1)  # (B,L,1)
    return (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


# =====================
# Drug 2D CNN -> patch tokens (B,49,d)
# =====================
class Drug2DCNNTokens(nn.Module):
    def __init__(self, d=256, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 224->112
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 112->56
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 56->28
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((7, 7))  # -> 7x7 = 49 tokens
        self.proj = nn.Linear(256, d)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, img):  # (B,3,H,W)
        x = self.conv(img)
        x = self.pool(x)  # (B,256,7,7)
        x = x.permute(0, 2, 3, 1).contiguous()  # (B,7,7,256)
        x = x.view(x.size(0), -1, 256)  # (B,49,256)
        x = self.proj(self.drop(x))  # (B,49,d)
        x = self.ln(x)
        return x


# =====================
# Drug token self-attn mixer (让 2D patch tokens 和 3D token 在进入 cross-attn 前先交互)
# =====================
class DrugTokenMixer(nn.Module):
    def __init__(self, d=256, n_layers=1, n_heads=8, ff=1024, dropout=0.1):
        super().__init__()
        if n_layers <= 0:
            self.enabled = False
            self.enc = None
            self.ln = nn.Identity()
            return
        self.enabled = True
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=ff,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):  # (B,Ld,d)
        if not self.enabled:
            return x
        return self.ln(self.enc(x))


# =====================
# Graph + GCN -> one structural token (B,1,d)
# 说明：默认先“安全可跑通”版本：3D分支仍用CPU + 可缓存（非端到端训练）
# =====================
def _get_attr(g, name):
    if isinstance(g, dict):
        return g.get(name, None)
    return getattr(g, name, None)


def _ensure_edge_index(edge_index: torch.Tensor):
    if edge_index is None or (not torch.is_tensor(edge_index)) or edge_index.dim() != 2:
        return None
    if edge_index.size(0) == 2:
        return edge_index
    if edge_index.size(1) == 2:
        return edge_index.t()
    return None


def gcn_agg(x, edge_index):
    """
    Trainable GCN aggregation.
    Segfault-guard: do index_add_ on CPU (no detach), then move back.
    Keeps gradients but avoids GPU index_add_ kernel instability.
    """
    if edge_index is None:
        return x
    ei = _ensure_edge_index(edge_index)
    if ei is None or (not torch.is_tensor(ei)) or ei.numel() == 0:
        return x

    # sanitize edge_index on CPU
    ei_cpu = ei.to("cpu")
    if ei_cpu.dtype != torch.long:
        ei_cpu = ei_cpu.long()

    n = int(x.size(0))
    if n <= 0:
        return x

    row = ei_cpu[0]
    col = ei_cpu[1]
    mask = (row >= 0) & (row < n) & (col >= 0) & (col < n)
    if mask.sum().item() == 0:
        return x
    row = row[mask]
    col = col[mask]

    # compute on CPU in fp32 (NO detach -> gradient flows)
    x32 = x.float()
    x_cpu = x32.to("cpu")

    deg = x_cpu.new_zeros(n)
    ones = x_cpu.new_ones(row.numel())
    deg.index_add_(0, row, ones)

    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

    out_cpu = x_cpu.new_zeros(x_cpu.shape)
    out_cpu.index_add_(0, row, x_cpu[col] * norm.unsqueeze(1))

    return out_cpu.to(device=x.device)


# 你脚本里已经有 _get_attr / _ensure_edge_index 就继续用；
# 下面只依赖：_get_attr(g,"x"), _ensure_edge_index(ei)
# 如果你没有 _get_attr，就用你原来的那个版本即可。

class ResGCNLayer(nn.Module):
    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.bn = nn.BatchNorm1d(d)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        # x: [N, d]
        h = self.lin(x)

        # GPU 聚合（不做 CPU 切换）
        if edge_index is not None and torch.is_tensor(edge_index) and edge_index.numel() > 0:
            # edge_index: [2, E]  row=dst, col=src
            row, col = edge_index[0], edge_index[1]

            deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
            deg.index_add_(0, row, torch.ones_like(row, dtype=x.dtype))

            deg_inv = deg.pow(-1)
            deg_inv = torch.where(torch.isfinite(deg_inv), deg_inv, torch.zeros_like(deg_inv))

            norm = deg_inv[row]  # [E]
            msg = h[col] * norm.unsqueeze(1)  # [E, d]

            out = torch.zeros_like(h)
            out.index_add_(0, row, msg)
            h = out

        # Residual + BN + Act
        h = h + x
        if h.size(0) > 1:
            h = self.bn(h)
        h = self.act(h)
        h = self.drop(h)
        return h


class ResGCN(nn.Module):
    """一条 ResGCN 分支：输入 x/edge_index -> 输出 node embedding [N, out]"""

    def __init__(self, out=128, dropout=0.1, layers=4):
        super().__init__()
        self.proj_in = nn.LazyLinear(out)  # 自动适配 x 的维度
        self.layers = nn.ModuleList([ResGCNLayer(out, dropout) for _ in range(layers)])
        self.final_proj = nn.Linear(out, out)

    def forward(self, x, edge_index):
        h = self.proj_in(x)
        for layer in self.layers:
            h = layer(h, edge_index)
        return self.final_proj(h)


class DrugGraphEncoder(nn.Module):
    def __init__(self, out=128, dropout=0.1, layers=4):
        super().__init__()
        # 双通道：conn / dist（和你现在 g1/g2 对应）
        self.g1 = ResGCN(out=out, dropout=dropout, layers=layers)
        self.g2 = ResGCN(out=out, dropout=dropout, layers=layers)
        self.proj = nn.Linear(out * 2, out)

    def forward(self, g):
        dev = next(self.parameters()).device

        x = _get_attr(g, "x")
        ei1 = _get_attr(g, "edge_index_conn")
        if ei1 is None:
            ei1 = _get_attr(g, "edge_index")

        ei2 = _get_attr(g, "edge_index_dist")
        if ei2 is None:
            ei2 = _get_attr(g, "edge_index2")
        if ei2 is None:
            ei2 = _get_attr(g, "edge_index_2")

        # ---- edge_index 搬到 GPU ----
        if torch.is_tensor(ei1):
            ei1 = _ensure_edge_index(ei1.to(dev)).long()
        else:
            ei1 = None

        if torch.is_tensor(ei2):
            ei2 = _ensure_edge_index(ei2.to(dev)).long()
        else:
            ei2 = None

        if ei1 is None and ei2 is not None:
            ei1 = ei2
        if ei2 is None and ei1 is not None:
            ei2 = ei1

        # ---- x 搬到 GPU；如果没有 x，用全 1 特征（节点数尽量从 edge_index 推断）----
        if not torch.is_tensor(x):
            if ei1 is not None and ei1.numel() > 0:
                n = int(torch.max(ei1).item()) + 1
            elif ei2 is not None and ei2.numel() > 0:
                n = int(torch.max(ei2).item()) + 1
            else:
                n = 1
            x = torch.ones(n, 1, device=dev)
        else:
            x = x.to(dev).float()
            if x.dim() == 1:
                x = x.view(-1, 1)

        # 如果两种边都没有，就当 MLP（只有 residual/linear，不聚合）
        h1_nodes = self.g1(x, ei1) if ei1 is not None else self.g1(x, None)
        h2_nodes = self.g2(x, ei2) if ei2 is not None else self.g2(x, None)

        h1 = h1_nodes.mean(dim=0, keepdim=True)  # [1, out]
        h2 = h2_nodes.mean(dim=0, keepdim=True)  # [1, out]
        return self.proj(torch.cat([h1, h2], dim=-1))  # [1, out]


def load_graph(path: str):
    return torch.load(path, map_location="cpu")


# =====================
# Cross-Attention blocks
# =====================
class CrossAttnBlock(nn.Module):
    def __init__(self, d=256, heads=8, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 4, d),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d)

    def forward(self, q, k, k_pad_mask=None):
        # q: (B,Lq,d) ; k: (B,Lk,d) ; k_pad_mask: (B,Lk) True=PAD
        qn = self.ln1(q)
        out, _ = self.attn(qn, k, k, key_padding_mask=k_pad_mask, need_weights=False)
        x = q + out
        x = x + self.ff(self.ln2(x))
        return x


# =====================
# Head
# =====================
class DTIHead(nn.Module):
    def __init__(self, in_dim, hid1=512, hid2=256, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid1), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid1, hid2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid2, 2),  # 二分类，输出两个证据值
        )
        self.softplus = nn.Softplus()

    def forward(self, x):
        # 输出非负的证据值
        evidence = self.softplus(self.mlp(x))
        # 计算Dirichlet分布参数α = e + 1
        alpha = evidence + 1.0
        return alpha


# =====================
# Main model: EUQTri-DTI
# Protein Transformer + 2D image CNN tokens + 3D dual-channel GCN token
# + intra-drug token mixer + bidirectional cross-attention
# =====================
class EUQTriDTI(nn.Module):
    def __init__(self, mode: str = "euqtri_dti", dropout=0.1, d=256, g_dim=128,
                 prot_layers=2, prot_heads=8, prot_ff=1024,
                 drug_layers=1, drug_heads=8, drug_ff=1024,
                 ca_heads=8, ca_layers=2, g_index=None, g_vecs=None):
        super().__init__()
        self.mode = "euqtri_dti"
        self.use_img = True
        self.use_g = True
        self.ca_layers = builtins.int(ca_layers)

        self.g_index = g_index
        self.g_vecs = g_vecs  # CPU tensor (N,g_dim) if provided

        self.prot = ProteinTransformerTokens(
            d=d, n_layers=prot_layers, n_heads=prot_heads, ff=prot_ff, dropout=dropout
        )

        # 0=image, 1=graph
        self.modality_emb = nn.Embedding(2, d)

        # 缓存 graph 对象（不是缓存 gvec 输出），不会破坏端到端训练
        self._graph_cache = OrderedDict()
        self._graph_cache_max = 2000  # 你原来写的值

        if self.use_img:
            self.img_tok = Drug2DCNNTokens(d=d, dropout=dropout)

        if self.use_g:
            # ✅ GCN 会跟随整个 model.to(device)，不允许在 forward 中搬到 CPU
            self.gcn = DrugGraphEncoder(out=g_dim, dropout=dropout)
            self.g_proj = nn.Linear(g_dim, d)

        # drug tokens 先 self-attn mixer
        self.drug_mixer = DrugTokenMixer(
            d=d, n_layers=drug_layers, n_heads=drug_heads, ff=drug_ff, dropout=dropout
        )

        # 交替双向 cross-attn
        self.p2d = nn.ModuleList([CrossAttnBlock(d=d, heads=ca_heads, dropout=dropout) for _ in range(self.ca_layers)])
        self.d2p = nn.ModuleList([CrossAttnBlock(d=d, heads=ca_heads, dropout=dropout) for _ in range(self.ca_layers)])

        # ========= 关键：EUQTri-DTI concatenation 后 pair_dim 变了 =========
        if self.mode == "euqtri_dti":
            pair_dim = d * 8  # zp2(2d) + zd_cat(2d) + prod(2d) + abs(2d)
        else:
            pair_dim = d * 4

        self.head = DTIHead(pair_dim, hid1=512, hid2=256, dropout=0.2)

        # ===== Auxiliary heads for 2D and 3D drug branches, Eq. (25)-(26) =====
        if self.mode == "euqtri_dti":
            self.aux_head_img = nn.Sequential(
                nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 2)
            )
            self.aux_head_graph = nn.Sequential(
                nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 2)
            )

    def _cached_gvec(self, path: str, out_device=None):
        """
        ✅ 按你的要求修复：
        - 绝对不要 self.gcn.to(cpu)
        - GCN 保持在它自己的 device 上（通常就是 model 的 device）
        - 为了稳定：在 GCN forward 内部禁用 autocast，保持 fp32
        - 缓存的是 graph 对象（CPU），不缓存 gvec 输出（避免破坏端到端训练）
        """
        if (path is None) or (str(path).strip() == ""):
            dev = out_device if out_device is not None else next(self.gcn.parameters()).device
            return torch.zeros((self.g_proj.in_features,), device=dev, dtype=torch.float32)

        # --- LRU: 取 graph ---
        g = self._graph_cache.get(path, None)
        if g is None:
            g = load_graph(path)  # CPU object
            self._graph_cache[path] = g
            if len(self._graph_cache) > self._graph_cache_max:
                self._graph_cache.popitem(last=False)  # evict oldest
        else:
            self._graph_cache.move_to_end(path)

        dev = next(self.gcn.parameters()).device
        if out_device is None:
            out_device = dev

        # --- GCN forward (force fp32, no model moving) ---
        if dev.type == "cuda":
            with torch.cuda.amp.autocast(enabled=False):
                v = self.gcn(g).squeeze(0).float()
        else:
            v = self.gcn(g).squeeze(0).float()

        if v.device != out_device:
            v = v.to(out_device, non_blocking=True)
        return v

    def forward(self, batch):
        # protein tokens
        Hp, p_pad = self.prot(batch["prot_ids"])  # (B,L,d), (B,L)

        # drug tokens
        toks = []
        if self.use_img:
            Xi = self.img_tok(batch["img"])  # (B,49,d)
            Xi = Xi + self.modality_emb(torch.zeros((1, 1), device=Xi.device, dtype=torch.long))
            toks.append(Xi)

        if self.use_g:
            if self.g_index is not None and self.g_vecs is not None:
                idx = [self.g_index[p] for p in batch["graph_path"]]
                g_feat = self.g_vecs[idx].to(Hp.device).float()  # (B,g_dim)
            else:
                g_vecs = [self._cached_gvec(p, out_device=Hp.device) for p in batch["graph_path"]]
                g_feat = torch.stack(g_vecs, dim=0).float()  # (B,g_dim)

            Xg = self.g_proj(g_feat).unsqueeze(1)  # (B,1,d)
            Xg = Xg + self.modality_emb(torch.ones((1, 1), device=Xg.device, dtype=torch.long))
            toks.append(Xg)

        Xd = torch.cat(toks, dim=1)  # (B,Ld,d)
        Xd = self.drug_mixer(Xd)

        # ===== AUX logits (before cross-attn) =====
        aux_logits_img = None
        aux_logits_graph = None
        if self.mode == "euqtri_dti" and self.training and self.use_img and self.use_g:
            z_i = Xd[:, :-1, :].mean(dim=1)  # (B,d)
            z_g = Xd[:, -1, :]  # (B,d)
            aux_logits_img = self.aux_head_img(z_i).squeeze(-1)
            aux_logits_graph = self.aux_head_graph(z_g).squeeze(-1)

        # alternating bi-cross-attn
        for i in range(self.ca_layers):
            Hp = self.p2d[i](Hp, Xd, k_pad_mask=None)
            Xd = self.d2p[i](Xd, Hp, k_pad_mask=p_pad)

        # pooling
        zp = masked_mean(Hp, p_pad)  # (B,d)

        # ========= 关键修改：删 gate，改 concat =========
        if self.mode == "euqtri_dti" and self.use_img and self.use_g and Xd.size(1) >= 2:
            zd_img = Xd[:, :-1, :].mean(dim=1)  # (B,d)
            zd_graph = Xd[:, -1, :]  # (B,d)

            zd_cat = torch.cat([zd_img, zd_graph], dim=-1)  # (B,2d)
            zp2 = torch.cat([zp, zp], dim=-1)  # (B,2d)

            pair = torch.cat([zp2, zd_cat, zp2 * zd_cat, torch.abs(zp2 - zd_cat)], dim=-1)  # (B,8d)
        else:
            zd = Xd.mean(dim=1)  # (B,d)
            pair = torch.cat([zp, zd, zp * zd, torch.abs(zp - zd)], dim=-1)  # (B,4d)

        alpha = self.head(pair)

        if self.mode == "euqtri_dti" and self.training:
            return alpha, aux_logits_img, aux_logits_graph
        else:
            return alpha


# =====================
# dataset/collate
# =====================
class Stage2DS(Dataset):
    def __init__(self, rows, mode, img_size=224, max_prot_len=1024):
        import builtins as _b
        self.rows = rows
        self.mode = mode
        self.img_size = _b.int(img_size)
        self.max_prot_len = _b.int(max_prot_len)

    def __len__(self):
        return len(self.rows)

    def _img(self, pth):
        with Image.open(pth) as im:
            im = im.convert("RGB").resize((self.img_size, self.img_size))
            arr = np.asarray(im).copy()
        x = torch.from_numpy(arr).float() / 255.0
        return x.permute(2, 0, 1)

    def __getitem__(self, i):
        (pair_id, drug_id, target_id, label,
         image_path, drug_point_path,
         uniprot_id, sequence, seq_len,
         drug_graph_path) = self.rows[i]

        out = {
            # 不用 builtins.float，避免任何污染；int/float都能直接tensor
            "label": torch.as_tensor(label).float(),
            "prot_ids": encode_seq(sequence, self.max_prot_len),
        }

        if self.mode == "euqtri_dti":
            out["img"] = self._img(image_path)

        if self.mode == "euqtri_dti":
            out["graph_path"] = drug_graph_path

        return out


def collate(batch):
    out = {
        "label": torch.stack([b["label"] for b in batch], 0),
        "prot_ids": torch.stack([b["prot_ids"] for b in batch], 0),
    }
    if "img" in batch[0]:
        out["img"] = torch.stack([b["img"] for b in batch], 0)
    if "graph_path" in batch[0]:
        out["graph_path"] = [b["graph_path"] for b in batch]
    return out


# =====================
# metrics (no sklearn)
# =====================
def _safe_div(a, b): return a / b if b != 0 else 0.0


def binary_prf1(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    return prec, rec, f1


def roc_auc_binary(y_true, y_score):
    pairs = [(builtins.float(s), builtins.int(y)) for y, s in zip(y_true, y_score)]
    n = builtins.len(pairs)
    if n == 0:
        return 0.5
    n_pos = sum(l for _, l in pairs)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pairs.sort(key=lambda x: x[0])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        s0 = pairs[i][0]
        while j + 1 < n and pairs[j + 1][0] == s0:
            j += 1
        avg_rank = ((i + 1) + (j + 1)) / 2.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    sum_pos_ranks = 0.0
    for r, (_, lab) in zip(ranks, pairs):
        if lab == 1:
            sum_pos_ranks += r
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return builtins.float(auc)


def average_precision_binary(y_true, y_score):
    n_pos = sum(1 for y in y_true if y == 1)
    if n_pos == 0:
        return builtins.float("nan")
    idx = sorted(range(builtins.len(y_true)), key=lambda i: y_score[i], reverse=True)
    tp = 0
    sum_prec = 0.0
    for k, i in enumerate(idx, start=1):
        if y_true[i] == 1:
            tp += 1
            sum_prec += tp / k
    return sum_prec / n_pos


def compute_metrics(y_true, y_prob, thr=0.5):
    y_pred = [1 if p >= thr else 0 for p in y_prob]
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / builtins.len(y_true)
    prec, rec, f1 = binary_prf1(y_true, y_pred)
    auc = roc_auc_binary(y_true, y_prob)
    ap = average_precision_binary(y_true, y_prob)
    return {"ACC": acc, "Prec": prec, "Recall": rec, "F1": f1, "ROC_AUC": auc, "PR_AUC": ap}


def dirichlet_kl_to_uniform(alpha_tilde):
    """
    KL[Dir(alpha_tilde) || Dir(1,...,1)] used in Eq. (24).

    This implementation computes lgamma/digamma on CPU to avoid CUDA/NVRTC
    architecture errors on some server environments. The device transfer remains
    differentiable in PyTorch, so gradients can still flow back to alpha.
    """
    orig_device = alpha_tilde.device

    alpha_cpu = alpha_tilde.float().clamp(min=1e-6).to("cpu")

    K = alpha_cpu.size(-1)
    sum_alpha = alpha_cpu.sum(dim=-1, keepdim=True)

    log_B_alpha = torch.lgamma(alpha_cpu).sum(dim=-1, keepdim=True) - torch.lgamma(sum_alpha)
    log_B_uniform = -torch.lgamma(
        torch.tensor(float(K), device=alpha_cpu.device, dtype=alpha_cpu.dtype)
    )

    digamma_alpha = torch.digamma(alpha_cpu)
    digamma_sum = torch.digamma(sum_alpha)

    kl = (
        log_B_uniform
        - log_B_alpha
        + ((alpha_cpu - 1.0) * (digamma_alpha - digamma_sum)).sum(dim=-1, keepdim=True)
    )

    return kl.squeeze(-1).to(orig_device)

def edl_loss(alpha, target, annealing_step=1.0):
    """
    EDL loss consistent with Eq. (24):

        L_EDL = sum_k y_k (log S - log alpha_k)
                + lambda_t KL[Dir(alpha_tilde) || Dir(1,...,1)]

    where:
        alpha_tilde = y + (1 - y) * alpha
    """
    alpha = alpha.float().clamp(min=1e-6)
    target = target.long()

    target_one_hot = torch.zeros_like(alpha)
    target_one_hot.scatter_(1, target.view(-1, 1), 1.0)

    S = alpha.sum(dim=-1, keepdim=True)

    nll = torch.sum(
        target_one_hot * (torch.log(S) - torch.log(alpha)),
        dim=-1,
    )

    alpha_tilde = target_one_hot + (1.0 - target_one_hot) * alpha

    kl = dirichlet_kl_to_uniform(alpha_tilde)

    loss = nll + float(annealing_step) * kl

    return loss.mean()
@torch.no_grad()
def eval_model(model, loader, device, use_amp: bool, tag="VAL"):
    model.eval()
    y_true, y_prob, y_uncertainty, y_entropy = [], [], [], []
    t_eval0 = time.time()
    n = len(loader)

    for it, batch in enumerate(loader, start=1):
        if it == 1 or it % 50 == 0 or it == n:
            print(f"[{tag}] iter {it}/{n} elapsed={(time.time() - t_eval0) / 60:.1f}m", flush=True)

        for k in ("label", "prot_ids", "img"):
            if k in batch:
                batch[k] = batch[k].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
            out = model(batch)
            if isinstance(out, tuple):
                alpha, aux_img, aux_g = out
            else:
                alpha = out

            # 计算概率 p = alpha / sum(alpha)
            sum_alpha = alpha.sum(dim=-1, keepdim=True)
            p = alpha / sum_alpha
            prob = p[:, 1].detach().cpu().tolist()

            # 计算epistemic uncertainty u = C / sum(alpha)
            C = alpha.size(-1)  # 类别数
            u = C / sum_alpha.squeeze(-1)
            uncertainty = u.detach().cpu().tolist()

            # 计算predictive entropy H(p)
            Hp = -torch.sum(p * torch.log(p + 1e-10), dim=-1)
            entropy = Hp.detach().cpu().tolist()

        lab = batch["label"].detach().cpu().tolist()
        y_true.extend([1 if x >= 0.5 else 0 for x in lab])
        y_prob.extend([float(x) for x in prob])
        y_uncertainty.extend([float(x) for x in uncertainty])
        y_entropy.extend([float(x) for x in entropy])

    print(f"[{tag}] done in {(time.time() - t_eval0) / 60:.1f}m", flush=True)

    # 计算评估指标
    metrics = compute_metrics(y_true, y_prob)

    # 添加不确定性指标
    if y_uncertainty:
        metrics["Mean_Uncertainty"] = sum(y_uncertainty) / len(y_uncertainty)
        metrics["Mean_Entropy"] = sum(y_entropy) / len(y_entropy)

    return metrics


# =====================
# main/train
# =====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split_json", required=True)

    ap.add_argument(
        "--mode",
        default="euqtri_dti",
        choices=["euqtri_dti"],
        help="Model name. Only EUQTri-DTI is exposed in this reproduction script.",
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gvec_pt", default="",
                    help="precomputed gvec pt (paths+vecs). avoid torch.load(graph) during training")

    # protocol defaults (论文协议默认值)
    ap.add_argument("--seed", type=builtins.int, default=2021)
    ap.add_argument("--epochs", type=builtins.int, default=100)
    ap.add_argument("--early_patience", type=builtins.int, default=8)

    ap.add_argument("--lr", type=builtins.float, default=2e-4)
    ap.add_argument("--wd", type=builtins.float, default=1e-2)
    ap.add_argument("--dropout", type=builtins.float, default=0.1)

    ap.add_argument("--batch_size", type=builtins.int, default=128)
    ap.add_argument("--accum", type=builtins.int, default=1)
    ap.add_argument("--clip", type=builtins.float, default=1.0)

    ap.add_argument("--img_size", type=builtins.int, default=224)
    ap.add_argument("--max_prot_len", type=builtins.int, default=1024)

    # dims
    ap.add_argument("--d", type=builtins.int, default=256)
    ap.add_argument("--g_dim", type=builtins.int, default=128)

    # protein transformer
    ap.add_argument("--prot_layers", type=builtins.int, default=2)
    ap.add_argument("--prot_heads", type=builtins.int, default=8)
    ap.add_argument("--prot_ff", type=builtins.int, default=1024)

    # drug token mixer
    ap.add_argument("--drug_layers", type=builtins.int, default=1)  # 0=关闭
    ap.add_argument("--drug_heads", type=builtins.int, default=8)
    ap.add_argument("--drug_ff", type=builtins.int, default=1024)

    # cross-attn
    ap.add_argument("--ca_heads", type=builtins.int, default=8)
    ap.add_argument("--ca_layers", type=builtins.int, default=2)

    ap.add_argument("--workers", type=builtins.int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--amp", action="store_true")  # CUDA 上建议开
    ap.add_argument("--resume", action="store_true", help="resume from best_{mode}_seed{seed}.pt in out_dir")

    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    # speed knobs (safe)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t_begin = time.time()
    print("[BOOT] reading CSV...", flush=True)
    rows = load_csv_rows(args.csv)
    print(f"[BOOT] CSV rows={builtins.len(rows)} time={time.time() - t_begin:.1f}s", flush=True)

    print("[BOOT] reading split...", flush=True)
    tr, va, te = load_split(args.split_json, rows)
    print(
        f"[BOOT] split lens train/val/test={builtins.len(tr)}/{builtins.len(va)}/{builtins.len(te)} time={time.time() - t_begin:.1f}s",
        flush=True)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    use_amp = (args.amp and device.type == "cuda")
    print("[INFO] device:", device, "amp:", use_amp, flush=True)
    print("[INFO] mode:", args.mode, flush=True)

    # ---- load precomputed gvec (optional) ----
    g_i = None
    g_vecs = None
    if args.mode == "euqtri_dti" and args.gvec_pt:
        gd = torch.load(args.gvec_pt, map_location="cpu")
        if isinstance(gd, dict) and "paths" in gd and "vecs" in gd:
            g_paths = list(gd["paths"])
            g_vecs = gd["vecs"].contiguous()  # (N,g_dim) on CPU
            g_i = {p: i for i, p in enumerate(g_paths)}
            print(f"[BOOT] loaded gvec N={builtins.len(g_paths)} vecs={tuple(g_vecs.shape)} from {args.gvec_pt}",
                  flush=True)
        else:
            raise ValueError("gvec_pt format invalid: need dict with paths+vecs")

    model = EUQTriDTI(
        mode=args.mode, dropout=args.dropout, d=args.d, g_dim=args.g_dim,
        prot_layers=args.prot_layers, prot_heads=args.prot_heads, prot_ff=args.prot_ff,
        drug_layers=args.drug_layers, drug_heads=args.drug_heads, drug_ff=args.drug_ff,
        ca_heads=args.ca_heads, ca_layers=args.ca_layers,
        g_index=g_i, g_vecs=g_vecs
    ).to(device)

    pin = (device.type == "cuda")
    train_loader = DataLoader(Stage2DS(tr, args.mode, args.img_size, args.max_prot_len),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin, collate_fn=collate)
    val_loader = DataLoader(Stage2DS(va, args.mode, args.img_size, args.max_prot_len),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin, collate_fn=collate)
    test_loader = DataLoader(Stage2DS(te, args.mode, args.img_size, args.max_prot_len),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=pin, collate_fn=collate)
    try:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.wd,
            foreach=False,
        )
    except TypeError:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.wd,
        )
    aux_crit = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_auc, patience = -1.0, 0
    best_path = os.path.join(args.out_dir, f"best_{args.mode}_seed{args.seed}.pt")

    start_epoch = 1
    if args.resume and os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            best_auc = float(ckpt.get("best_val_auc", best_auc))
            patience = int(ckpt.get("patience", 0))
            start_epoch = int(ckpt.get("epoch", 0)) + 1

            # optimizer / scaler (new ckpt will include them)
            if "opt" in ckpt:
                opt.load_state_dict(ckpt["opt"])
            if (ckpt.get("scaler", None) is not None) and use_amp:
                try:
                    scaler.load_state_dict(ckpt["scaler"])
                except Exception:
                    pass

            print(f"[RESUME] loaded {best_path} start_epoch={start_epoch} best_auc={best_auc:.4f} patience={patience}",
                  flush=True)
        else:
            print(f"[RESUME] {best_path} missing 'model', skip.", flush=True)
    t0 = time.time()

    # EDL参数
    edl_annealing_steps = 10
    aux_weight = 0.3

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n===== EPOCH {epoch}/{args.epochs} =====", flush=True)
        model.train()
        opt.zero_grad(set_to_none=True)

        t_epoch0 = time.time()
        running = 0.0
        step = 0

        for step, batch in enumerate(train_loader, start=1):
            for k in ("label", "prot_ids", "img"):
                if k in batch:
                    batch[k] = batch[k].to(device, non_blocking=True)

            # 计算EDL退火参数
            annealing_step = min(1.0, epoch / edl_annealing_steps)

            # 辅助损失warmup
            warmup_epochs = 3
            if epoch <= warmup_epochs:
                # 前3个epoch，辅助损失权重逐渐增加
                current_aux_weight = aux_weight * (epoch / warmup_epochs)
            else:
                current_aux_weight = aux_weight

            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(batch)
                if isinstance(out, tuple):
                    alpha, aux_img, aux_g = out
                else:
                    alpha, aux_img, aux_g = out, None, None

            # Loss is computed outside autocast to keep Dirichlet KL in float32.
            loss_main = edl_loss(alpha.float(), batch["label"], annealing_step)
            loss_raw = loss_main

            if (aux_img is not None) and (aux_g is not None):
                loss_raw = (
                        loss_main
                        + current_aux_weight * aux_crit(aux_img.float(), batch["label"].long())
                        + current_aux_weight * aux_crit(aux_g.float(), batch["label"].long())
                )

            loss = loss_raw / max(1, args.accum)
            scaler.scale(loss).backward()

            

            if step % args.accum == 0:
                # clip needs unscale
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)

                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            running += builtins.float(loss_raw.detach().cpu().item())

            if step == 1 or step % 50 == 0:
                lr = opt.param_groups[0]["lr"]
                avg = running / step
                elapsed = time.time() - t_epoch0
                print(f"[E{epoch}] step {step}/{builtins.len(train_loader)} "
                      f"loss={loss_raw.item():.4f} avg={avg:.4f} lr={lr:.2e} "
                      f"elapsed={elapsed / 60:.1f}m",
                      flush=True)

        # 防止 accum 最后没 step
        if step % args.accum != 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        print(f"[E{epoch}] epoch done. avg_loss={running / max(1, step):.4f} time={(time.time() - t_epoch0) / 60:.1f}m",
              flush=True)

        val_m = eval_model(model, val_loader, device, use_amp=use_amp)
        cur_auc = val_m["ROC_AUC"]
        if not np.isfinite(cur_auc):
            cur_auc = 0.0

        print(f"[VAL] epoch={epoch} ACC={val_m['ACC']:.4f} F1={val_m['F1']:.4f} "
              f"ROC_AUC={val_m['ROC_AUC']:.4f} PR_AUC={val_m['PR_AUC']:.4f} "
              f"Mean_Uncertainty={val_m.get('Mean_Uncertainty', 0):.4f} Mean_Entropy={val_m.get('Mean_Entropy', 0):.4f} "
              f"time={time.time() - t0:.1f}s",
              flush=True)

        if val_m["ROC_AUC"] > best_auc:
            best_auc = val_m["ROC_AUC"]
            patience = 0
            torch.save({
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "args": vars(args),
                "best_val_auc": float(best_auc),
                "epoch": int(epoch),
                "patience": int(patience),
            }, best_path)
            print(f"💾 Saved best: {best_path}", flush=True)
        else:
            patience += 1
            if patience >= args.early_patience:
                print(f"⏹ Early stop (best val ROC_AUC={best_auc:.4f})", flush=True)
                break

    ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device)

    test_m = eval_model(model, test_loader, device, use_amp=use_amp)
    out_json = os.path.join(args.out_dir, f"metrics_{args.mode}_seed{args.seed}.json")
    json.dump({"best_val_auc": builtins.float(best_auc), "test": test_m}, open(out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    tail = " ".join([f"{k}={test_m[k]:.4f}" for k in ["ACC", "Prec", "Recall", "F1", "ROC_AUC", "PR_AUC"]])
    edl_tail = " ".join([f"{k}={test_m[k]:.4f}" for k in ["Mean_Uncertainty", "Mean_Entropy"] if k in test_m])
    print(f"[TEST] mode={args.mode} seed={args.seed} {tail} {edl_tail}", flush=True)
    print("saved:", out_json, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
