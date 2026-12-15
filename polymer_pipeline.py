"""
AISEHack 2026 - Theme 2: Polymer Property Prediction (Tg [degC], Egc [eV])
==========================================================================
Multi-leg, from-scratch stacked ensemble:

  GNN legs   : D-MPNN + FiLM(descriptor) fusion. Trained in up to two flavors
               (multi-task 2-head, and single-task) -> each flavor is its own
               leg. Optional randomized-SMILES test-time augmentation (TTA).
  Tree legs  : LightGBM / XGBoost / CatBoost on an enriched tabular feature set
               (RDKit 2D descriptors + Morgan bits + Morgan counts + MACCS +
               Avalon), one model per target, same scaffold folds.
  Stacking   : a per-target non-negative least-squares (NNLS) meta-learner over
               every leg's out-of-fold (OOF) predictions -> final prediction.

Scoring mirrors the official metric: exact mean R^2 across the two targets,
estimated on Murcko-scaffold K-fold OOF predictions and used to fit the stack.

Constraints honored: trains from scratch, no external data, no pretrained
weights. Missing optional libraries (xgboost/catboost/scipy/avalon) are detected
and skipped gracefully. On Kaggle with internet off, attach offline wheels for
torch_geometric and `pip install --no-index --find-links=<wheels> ...`.
"""

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
import os
import copy
import math
import time
import random
import warnings
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, AllChem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

# --- optional libraries: detect, never crash if absent -----------------------
try:
    import lightgbm as lgb
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False
try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False
try:
    from catboost import CatBoostRegressor
    HAVE_CAT = True
except Exception:
    HAVE_CAT = False
try:
    from scipy.optimize import nnls
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False
try:
    from rdkit.Chem import MACCSkeys
    HAVE_MACCS = True
except Exception:
    HAVE_MACCS = False
try:
    from rdkit.Avalon import pyAvalonTools
    HAVE_AVALON = True
except Exception:
    HAVE_AVALON = False

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 2: CONFIG
# =============================================================================
def find_data_dir():
    """Locate the competition folder automatically inside /kaggle/input."""
    for root, _, files in os.walk("/kaggle/input"):
        if "train.csv" in files and "test.csv" in files:
            return root
    return "."  # local fallback


class CFG:
    DATA_DIR   = find_data_dir()
    TARGETS    = ["tg", "egc"]           # exact lowercase values in `target_type`
    N_TARGETS  = 2

    # --- ensemble composition (which legs to train & stack) -----------------
    GNN_VARIANTS = ["multitask", "singletask"]   # GNN legs; subset of these two
    USE_LGB    = False                   # dropped: 0.00 stack weight last run (dead weight)
    USE_XGB    = True
    USE_CAT    = True
    USE_GPU_TREES = True                 # run XGBoost/CatBoost on GPU (auto CPU
                                         # fallback if the GPU path errors).
    TTA        = 4                       # randomized-SMILES augmentations at GNN
                                         # inference (0 = off). Cheap diversity.

    # CV / ensembling
    CV_TYPE    = "scaffold"              # "scaffold" (robust, pessimistic) or
                                         # "random" (use if the competition test
                                         # is a RANDOM split -> matches the LB).
    N_FOLDS    = 5
    N_SEEDS    = 3                       # GNN seeds per fold per task group
    INNER_VAL_FOLDS = 8                  # early stopping uses 1/8 of the TRAINING fold
                                         # (scaffold-grouped), never the held-out fold,
                                         # so GNN OOF is as unbiased as the tree legs'.
    BASE_SEED  = 42

    # D-MPNN (bigger + longer than the v1 baseline)
    HIDDEN     = 400
    DEPTH      = 5                       # message-passing iterations
    DROPOUT    = 0.10

    # Descriptor branch / FiLM
    DESC_HIDDEN = 128

    # Optimization
    EPOCHS     = 200                     # 300 added only ~0.0015 OOF for +67 min;
    PATIENCE   = 40                      # 200 captures nearly all of it. Early stop on top.
    BATCH_SIZE = 64
    LR         = 1e-3
    WD         = 1e-6
    GRAD_CLIP  = 5.0
    HUBER_DELTA = 1.0                    # on standardized targets; set huge (~1e6) for MSE

    # Fingerprints (tree legs)
    FP_BITS    = 2048
    FP_RADIUS  = 2
    AVALON_BITS = 512

    # Tree-leg hyperparameters
    LGB_PARAMS = dict(
        n_estimators=1200, learning_rate=0.02, num_leaves=127,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        reg_lambda=1.0, min_child_samples=20, max_depth=-1,
        random_state=42, n_jobs=-1, verbosity=-1)
    XGB_PARAMS = dict(
        n_estimators=1500, learning_rate=0.02, max_depth=8,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0,
        min_child_weight=5, tree_method="hist",
        random_state=42, n_jobs=-1, verbosity=0)
    CAT_PARAMS = dict(
        iterations=1800, learning_rate=0.03, depth=8, l2_leaf_reg=3.0,
        random_seed=42, verbose=0, allow_writing_files=False)

    DEBUG      = False                   # True -> tiny, fast run for smoke testing
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def task_groups(multitask, n_targets):
    """Multi-task -> one group covering both targets; single-task -> one group
    per target. run_gnn_cv iterates these, so one code path serves both."""
    if multitask:
        return [list(range(n_targets))]
    return [[i] for i in range(n_targets)]


# =============================================================================
# SECTION 3: DATA MUNGING (LONG -> WIDE)
# =============================================================================
def load_data(cfg):
    """
    train.csv: smiles, target, target_type  (long)
    test.csv : id, smiles, target_type      (long)
    Pivot train to wide: one row per SMILES with [tg, egc] columns, NaN where a
    target was not measured -> multi-task learning with NaN masking.
    `aggfunc='mean'` merges duplicate measurements of the same polymer.
    """
    train = pd.read_csv(os.path.join(cfg.DATA_DIR, "train.csv"))
    test  = pd.read_csv(os.path.join(cfg.DATA_DIR, "test.csv"))

    train["target_type"] = train["target_type"].astype(str).str.strip().str.lower()
    test["target_type"]  = test["target_type"].astype(str).str.strip().str.lower()
    assert set(train["target_type"].unique()) <= set(cfg.TARGETS), \
        f"Unexpected target_type values: {train['target_type'].unique()}"

    wide = train.pivot_table(index="smiles", columns="target_type",
                             values="target", aggfunc="mean").reset_index()
    for t in cfg.TARGETS:
        if t not in wide.columns:
            wide[t] = np.nan
    wide = wide[["smiles"] + cfg.TARGETS]

    if cfg.DEBUG:
        wide = wide.sample(n=min(400, len(wide)), random_state=0).reset_index(drop=True)

    print(f"[data] train long rows: {len(train)} -> wide molecules: {len(wide)}")
    print(f"[data] label counts: " +
          ", ".join(f"{t}={wide[t].notna().sum()}" for t in cfg.TARGETS))
    return wide, test


# =============================================================================
# SECTION 4: RDKIT FEATURIZATION (graph + descriptors + multi-fingerprint)
# =============================================================================
def onek(value, choices):
    """One-hot with a trailing 'unknown' slot."""
    vec = [0] * (len(choices) + 1)
    vec[choices.index(value) if value in choices else len(choices)] = 1
    return vec


# Atomic number 0 == '*' wildcard (polymer repeat-unit attachment point) -> keep it!
ATOM_NUMS = [0, 1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
HYBRIDS = [Chem.HybridizationType.S, Chem.HybridizationType.SP,
           Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
           Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
              Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def atom_features(a):
    return (onek(a.GetAtomicNum(), ATOM_NUMS)
            + onek(a.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
            + onek(a.GetFormalCharge(), [-2, -1, 0, 1, 2])
            + onek(a.GetHybridization(), HYBRIDS)
            + onek(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + [1 if a.GetIsAromatic() else 0,
               1 if a.IsInRing() else 0,
               a.GetMass() * 0.01])


def bond_features(b):
    return (onek(b.GetBondType(), BOND_TYPES)
            + [1 if b.GetIsConjugated() else 0, 1 if b.IsInRing() else 0]
            + onek(int(b.GetStereo()), [0, 1, 2, 3, 4, 5]))


class MolData(Data):
    """PyG Data carrying rev_edge_index; must increment by #edges when batching."""
    def __inc__(self, key, value, *args, **kwargs):
        if key == "rev_edge_index":
            return self.edge_attr.size(0)
        return super().__inc__(key, value, *args, **kwargs)


# --- 2D descriptors (Ipc family excluded: numerically explodes on polymers) ---
DESC_EXCLUDE = {"Ipc", "AvgIpc"}
DESC_FUNCS = [(n, f) for n, f in Descriptors._descList if n not in DESC_EXCLUDE]
DESC_DIM = len(DESC_FUNCS)


def calc_descriptors(mol):
    """RDKit 2D descriptors; zeros fallback on any failure (per spec)."""
    if mol is None:
        return np.zeros(DESC_DIM, dtype=np.float32)
    vals = []
    for _, fn in DESC_FUNCS:
        try:
            vals.append(fn(mol))
        except Exception:
            vals.append(0.0)
    arr = np.asarray(vals, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e8, 1e8).astype(np.float32)


def _bv_to_np(bv, n):
    """ExplicitBitVect / IntSparseIntVect -> fixed-size float32 numpy array."""
    arr = np.zeros((n,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


def morgan_bits(mol, n_bits, radius):
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    return _bv_to_np(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits), n_bits)


def morgan_counts(mol, n_bits, radius):
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    try:
        return _bv_to_np(AllChem.GetHashedMorganFingerprint(mol, radius, nBits=n_bits), n_bits)
    except Exception:
        return np.zeros(n_bits, dtype=np.float32)


def maccs_bits(mol):
    if mol is None or not HAVE_MACCS:
        return np.zeros(167, dtype=np.float32)
    try:
        return _bv_to_np(MACCSkeys.GenMACCSKeys(mol), 167)
    except Exception:
        return np.zeros(167, dtype=np.float32)


def avalon_bits(mol, n_bits):
    if mol is None or not HAVE_AVALON:
        return np.zeros(n_bits, dtype=np.float32)
    try:
        return _bv_to_np(pyAvalonTools.GetAvalonFP(mol, nBits=n_bits), n_bits)
    except Exception:
        return np.zeros(n_bits, dtype=np.float32)


def tabular_features(smiles_list, cfg):
    """
    Feature matrix for the tree legs: descriptors + several complementary
    fingerprints. Which blocks are included is decided once (by availability),
    so every molecule gets an identical, fixed-width vector.
    """
    rows = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        blocks = [calc_descriptors(mol),
                  morgan_bits(mol, cfg.FP_BITS, cfg.FP_RADIUS),
                  morgan_counts(mol, cfg.FP_BITS, cfg.FP_RADIUS)]
        if HAVE_MACCS:
            blocks.append(maccs_bits(mol))
        if HAVE_AVALON:
            blocks.append(avalon_bits(mol, cfg.AVALON_BITS))
        rows.append(np.concatenate(blocks))
    X = np.asarray(rows, dtype=np.float32)
    print(f"[feat] tabular matrix: {X.shape} "
          f"(desc={DESC_DIM}, morgan_bits+counts={2*cfg.FP_BITS}, "
          f"maccs={'167' if HAVE_MACCS else '0'}, "
          f"avalon={cfg.AVALON_BITS if HAVE_AVALON else 0})")
    return X


def random_smiles(smi):
    """A non-canonical random SMILES for the same molecule (TTA); safe fallback."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    try:
        return Chem.MolToSmiles(mol, doRandom=True, canonical=False)
    except Exception:
        return smi


def mol_to_graph(smiles, y=None, desc=None):
    """
    SMILES -> MolData (directed-edge graph + descriptors + masked labels).
    `desc` may be a precomputed descriptor vector (invariant to SMILES
    randomization) to skip recomputation -- used by TTA to save a lot of CPU.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:                       # unparseable: fall back to methane graph
        mol = Chem.MolFromSmiles("C")     # + zero descriptors (never crash at test)
        if desc is None:
            desc = np.zeros(DESC_DIM, dtype=np.float32)
    elif desc is None:
        desc = calc_descriptors(mol)

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    ei, ea = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        ei += [[i, j], [j, i]]            # both directions, adjacent pairs
        ea += [bf, bf]
    if ei:
        edge_index = torch.tensor(ei, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(ea, dtype=torch.float)
    else:                                 # single-atom molecule
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr  = torch.zeros(0, len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0))), dtype=torch.float)
    rev = torch.arange(edge_attr.size(0)) ^ 1   # edge 2k <-> 2k+1

    yv = torch.full((1, CFG.N_TARGETS), float("nan")) if y is None \
         else torch.tensor([y], dtype=torch.float)
    return MolData(x=x, edge_index=edge_index, edge_attr=edge_attr,
                   rev_edge_index=rev, desc=torch.tensor([desc]), y=yv)


ATOM_FDIM = mol_to_graph("CC").x.size(1)
BOND_FDIM = mol_to_graph("CC").edge_attr.size(1)


# =============================================================================
# SECTION 5: MODEL — D-MPNN + FiLM FUSION + HEADS
# =============================================================================
def scatter_sum(src, index, dim_size):
    out = torch.zeros(dim_size, src.size(-1), device=src.device, dtype=src.dtype)
    return out.index_add_(0, index, src)


class DMPNNEncoder(nn.Module):
    """Directed MPNN (Yang et al., chemprop-style), implemented from scratch."""
    def __init__(self, hidden, depth, dropout):
        super().__init__()
        self.depth = depth
        self.W_i = nn.Linear(ATOM_FDIM + BOND_FDIM, hidden, bias=False)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(ATOM_FDIM + hidden, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, rev, batch, num_graphs):
        src, dst = edge_index
        h0 = F.relu(self.W_i(torch.cat([x[src], edge_attr], dim=1)))  # [E,H]
        h = h0
        for _ in range(self.depth - 1):
            node_in = scatter_sum(h, dst, x.size(0))                  # [V,H]
            m = node_in[src] - h[rev]
            h = self.drop(F.relu(h0 + self.W_h(m)))
        node_in = scatter_sum(h, dst, x.size(0))
        hv = self.drop(F.relu(self.W_o(torch.cat([x, node_in], dim=1))))  # [V,H]
        gsum = scatter_sum(hv, batch, num_graphs)
        cnt = scatter_sum(torch.ones(x.size(0), 1, device=x.device), batch, num_graphs)
        return gsum / cnt.clamp(min=1)


class PolymerNet(nn.Module):
    """
    D-MPNN graph branch modulated by a descriptor branch via FiLM:
        z = (1 + gamma(d)) * g + beta(d)
    `n_out` heads (2 for multi-task, 1 for single-task). Standardization stats
    live in buffers so every checkpoint is self-contained (per-fold, no leakage).
    """
    def __init__(self, cfg, desc_mean, desc_std, y_mean, y_std, n_out):
        super().__init__()
        self.encoder = DMPNNEncoder(cfg.HIDDEN, cfg.DEPTH, cfg.DROPOUT)
        self.desc_mlp = nn.Sequential(
            nn.Linear(DESC_DIM, cfg.DESC_HIDDEN), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
            nn.Linear(cfg.DESC_HIDDEN, cfg.DESC_HIDDEN), nn.ReLU())
        self.film = nn.Linear(cfg.DESC_HIDDEN, 2 * cfg.HIDDEN)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)  # identity start
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(cfg.HIDDEN, cfg.HIDDEN // 2), nn.ReLU(),
                          nn.Dropout(cfg.DROPOUT), nn.Linear(cfg.HIDDEN // 2, 1))
            for _ in range(n_out)])
        for name, val in [("desc_mean", desc_mean), ("desc_std", desc_std),
                          ("y_mean", y_mean), ("y_std", y_std)]:
            self.register_buffer(name, torch.as_tensor(val, dtype=torch.float))

    def forward(self, data):
        g = self.encoder(data.x, data.edge_index, data.edge_attr,
                         data.rev_edge_index, data.batch, data.num_graphs)
        d = (data.desc - self.desc_mean) / self.desc_std
        d = self.desc_mlp(torch.clamp(d, -10, 10))
        gamma, beta = self.film(d).chunk(2, dim=-1)
        z = (1 + gamma) * g + beta
        return torch.cat([h(z) for h in self.heads], dim=-1)   # [B,n_out], scaled

    def unscale(self, pred):
        return pred * self.y_std + self.y_mean


# =============================================================================
# SECTION 6: LOSS (masked Huber surrogate) & EXACT R^2 METRIC
# =============================================================================
def masked_huber(pred, y_raw, y_mean, y_std, delta):
    """Huber on per-target STANDARDIZED labels with NaN masking."""
    mask = torch.isfinite(y_raw).float()
    y_s = (torch.nan_to_num(y_raw) - y_mean) / y_std
    err = F.huber_loss(pred, y_s, reduction="none", delta=delta)
    return (err * mask).sum() / mask.sum().clamp(min=1)


def r2_score_np(y_true, y_pred):
    """Exact coefficient of determination, NaN-aware."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 2:
        return np.nan
    yt, yp = y_true[m], y_pred[m]
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


def mean_r2(y_true, y_pred, targets=CFG.TARGETS):
    """Official metric: mean R^2 across targets. Returns (mean, per-target dict)."""
    per = {t: r2_score_np(y_true[:, i], y_pred[:, i]) for i, t in enumerate(targets)}
    vals = [v for v in per.values() if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else np.nan), per


def group_mean_r2(y_true, y_pred_group, gidx):
    """Mean R^2 over the targets in one task group (cols align to gidx)."""
    vals = []
    for j, gi in enumerate(gidx):
        r = r2_score_np(y_true[:, gi], y_pred_group[:, j])
        if np.isfinite(r):
            vals.append(r)
    return float(np.mean(vals)) if vals else np.nan


# =============================================================================
# SECTION 7: SCAFFOLD SPLIT CV
# =============================================================================
def scaffold_kfold(smiles_list, n_folds, seed, verbose=True):
    """Murcko-scaffold grouped K-fold (balanced greedy assignment)."""
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        try:
            sc = MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
        except Exception:
            sc = ""
        groups[sc if sc else f"acyclic::{smi}"].append(i)

    rng = random.Random(seed)
    sets = list(groups.values())
    rng.shuffle(sets)
    sets.sort(key=len, reverse=True)
    fold_of = np.zeros(len(smiles_list), dtype=int)
    sizes = [0] * n_folds
    for idx_set in sets:
        f = int(np.argmin(sizes))
        for i in idx_set:
            fold_of[i] = f
        sizes[f] += len(idx_set)
    if verbose:
        print(f"[cv] scaffold groups: {len(sets)}, fold sizes: {sizes}")
    return fold_of


def random_kfold(n, n_folds, seed):
    """Plain shuffled K-fold. Use when the competition test set is a RANDOM split
    (scaffold CV is pessimistic if train/test are not scaffold-disjoint)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    fold_of = np.zeros(n, dtype=int)
    for f, chunk in enumerate(np.array_split(idx, n_folds)):
        fold_of[chunk] = f
    print(f"[cv] random {n_folds}-fold, sizes: "
          f"{[int((fold_of == f).sum()) for f in range(n_folds)]}")
    return fold_of


def make_folds(cfg, smiles_list):
    """Dispatch on CFG.CV_TYPE."""
    if cfg.CV_TYPE == "random":
        return random_kfold(len(smiles_list), cfg.N_FOLDS, cfg.BASE_SEED)
    return scaffold_kfold(smiles_list, cfg.N_FOLDS, cfg.BASE_SEED)


# =============================================================================
# SECTION 8: GNN LEG (train + OOF + TTA inference)
# =============================================================================
@torch.no_grad()
def predict(model, loader, device):
    """Unscaled predictions [N, n_out] in original units (degC / eV)."""
    model.eval()
    out = []
    for batch in loader:
        batch = batch.to(device)
        out.append(model.unscale(model(batch)).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_one_model(cfg, train_graphs, val_graphs, y_val_raw, gidx,
                    desc_stats, y_stats, seed, tag):
    """Train one D-MPNN+FiLM model responsible for the targets in `gidx`."""
    seed_everything(seed)
    device = cfg.DEVICE
    model = PolymerNet(cfg, *desc_stats, *y_stats, n_out=len(gidx)).to(device)

    tr_loader = DataLoader(train_graphs, batch_size=cfg.BATCH_SIZE, shuffle=True)
    va_loader = DataLoader(val_graphs, batch_size=cfg.BATCH_SIZE * 2, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.LR, epochs=cfg.EPOCHS, steps_per_epoch=len(tr_loader),
        pct_start=0.1)

    best_r2, best_state, best_epoch, bad = -np.inf, None, -1, 0
    for epoch in range(cfg.EPOCHS):
        model.train()
        for batch in tr_loader:
            batch = batch.to(device)
            y_sub = batch.y[:, gidx]
            loss = masked_huber(model(batch), y_sub, model.y_mean, model.y_std,
                                cfg.HUBER_DELTA)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            opt.step()
            sched.step()

        val_pred = predict(model, va_loader, device)
        vr2 = group_mean_r2(y_val_raw, val_pred, gidx)
        if np.isfinite(vr2) and vr2 > best_r2:
            best_r2, best_epoch, bad = vr2, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"    [{tag}] best val group-R2 = {best_r2:.4f} @ epoch {best_epoch}")
    return model.cpu(), best_r2


def run_gnn_cv(cfg, graphs, y_all, desc_all, folds, multitask, variant_id, smiles):
    """
    Scaffold CV for one GNN flavor. Returns models=list of (gidx, model) and
    OOF preds [N, N_TARGETS]. `variant_id` offsets seeds so multi-task and
    single-task flavors don't produce identical models.

    Early stopping picks the epoch on an inner scaffold split of the training
    fold. Selecting it on the held-out fold (the previous behaviour) leaks: the
    reported OOF R2 is optimistic, and the stacker, fitted on those OOF preds,
    over-weights the GNN legs relative to the tree legs, which have no such
    selection step.
    """
    groups = task_groups(multitask, cfg.N_TARGETS)
    oof = np.full_like(y_all, np.nan, dtype=np.float64)
    models = []

    for fold in range(cfg.N_FOLDS):
        outer_tr = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        inner = scaffold_kfold([smiles[i] for i in outer_tr], cfg.INNER_VAL_FOLDS,
                               cfg.BASE_SEED + 7 * fold + 1, verbose=False)
        es_idx = outer_tr[inner == 0]          # early-stopping set
        tr_idx = outer_tr[inner != 0]          # fit set
        tr_g = [graphs[i] for i in tr_idx]
        es_g = [graphs[i] for i in es_idx]
        va_g = [graphs[i] for i in va_idx]

        dm = desc_all[tr_idx].mean(0)
        ds = desc_all[tr_idx].std(0);  ds[ds < 1e-6] = 1.0

        print(f"[fold {fold}] fit={len(tr_idx)} early-stop={len(es_idx)} held-out={len(va_idx)}")
        for gidx in groups:
            gname = "+".join(cfg.TARGETS[i] for i in gidx)
            ym = np.nanmean(y_all[tr_idx][:, gidx], axis=0)
            ys = np.nanstd(y_all[tr_idx][:, gidx], axis=0);  ys[ys < 1e-6] = 1.0

            seed_preds = []
            for s in range(cfg.N_SEEDS):
                seed = (cfg.BASE_SEED + 100000 * variant_id + 1000 * fold
                        + 100 * gidx[0] + s)
                model, _ = train_one_model(
                    cfg, tr_g, es_g, y_all[es_idx], gidx,
                    (dm, ds), (ym, ys), seed, tag=f"v{variant_id}/fold{fold}/{gname}/seed{s}")
                models.append((gidx, model))
                va_loader = DataLoader(va_g, batch_size=cfg.BATCH_SIZE * 2)
                seed_preds.append(predict(model.to(cfg.DEVICE), va_loader, cfg.DEVICE))
                model.cpu()

            ens = np.mean(seed_preds, axis=0)
            for j, gi in enumerate(gidx):
                oof[va_idx, gi] = ens[:, j]

    m, per = mean_r2(y_all, oof)
    tag = "multitask" if multitask else "singletask"
    print(f"[GNN {tag} OOF] MEAN R2: {m:.4f}  {per}")
    return models, oof


def _wide_from_models(cfg, models, graphs):
    """Average every model covering each target -> wide preds [M, N_TARGETS]."""
    loader = DataLoader(graphs, batch_size=cfg.BATCH_SIZE * 2)
    sums = np.zeros((len(graphs), cfg.N_TARGETS), dtype=np.float64)
    counts = np.zeros(cfg.N_TARGETS, dtype=np.float64)
    for gidx, model in models:
        p = predict(model.to(cfg.DEVICE), loader, cfg.DEVICE)
        model.cpu()
        for j, gi in enumerate(gidx):
            sums[:, gi] += p[:, j]
            counts[gi] += 1
    return sums / np.clip(counts, 1, None)


def predict_test_wide(cfg, models, uniq_smiles):
    """Test-set wide preds with optional randomized-SMILES TTA (averaged).
    Descriptors are computed once per molecule and reused across augmentations
    (they're invariant to SMILES randomization) -> only graph structure is rebuilt."""
    descs = [calc_descriptors(Chem.MolFromSmiles(s)) for s in uniq_smiles]
    base = [mol_to_graph(s, desc=d) for s, d in zip(uniq_smiles, descs)]
    acc = _wide_from_models(cfg, models, base)
    n = 1
    for _ in range(cfg.TTA):
        aug = [mol_to_graph(random_smiles(s), desc=d) for s, d in zip(uniq_smiles, descs)]
        acc = acc + _wide_from_models(cfg, models, aug)
        n += 1
    return acc / n


# =============================================================================
# SECTION 9: TREE LEGS (LightGBM / XGBoost / CatBoost)
# =============================================================================
def run_tree_leg(cfg, X_tr, X_te, y_all, folds, make_model, name):
    """
    One regressor per target, same scaffold folds. Trains on each fold's labeled
    train rows, predicts held-out rows (-> OOF) and the whole test set (-> mean
    over folds). Returns oof [N, N_TARGETS], test_pred [U, N_TARGETS].
    """
    oof = np.full_like(y_all, np.nan, dtype=np.float64)
    test_pred = np.zeros((X_te.shape[0], cfg.N_TARGETS), dtype=np.float64)
    for i, t in enumerate(cfg.TARGETS):
        yt = y_all[:, i]
        te_fold = []
        for fold in range(cfg.N_FOLDS):
            tr = (folds != fold) & np.isfinite(yt)
            va = (folds == fold) & np.isfinite(yt)
            if tr.sum() == 0:
                continue
            model = make_model()
            model.fit(X_tr[tr], yt[tr])
            if va.sum() > 0:
                oof[va, i] = model.predict(X_tr[va])
            te_fold.append(model.predict(X_te))
        if te_fold:
            test_pred[:, i] = np.mean(te_fold, axis=0)
        print(f"[{name}] {t}: OOF R2 = {r2_score_np(y_all[:, i], oof[:, i]):.4f}")
    m, per = mean_r2(y_all, oof)
    print(f"[{name} OOF] MEAN R2: {m:.4f}  {per}")
    return oof, test_pred


def _leg_with_fallback(cfg, X_tr, X_te, y_all, folds, gpu_make, cpu_make, name):
    """Try the GPU factory (if enabled); on any error, retry the whole leg on CPU."""
    if cfg.USE_GPU_TREES and gpu_make is not None:
        try:
            return run_tree_leg(cfg, X_tr, X_te, y_all, folds, gpu_make, name + "-gpu")
        except Exception as e:
            print(f"[{name}] GPU path failed ({type(e).__name__}: {e}) -> CPU fallback")
    return run_tree_leg(cfg, X_tr, X_te, y_all, folds, cpu_make, name)


def build_tree_legs(cfg, smiles, uniq, y_all, folds):
    """Build the enabled tree legs; returns list of (name, oof, test)."""
    legs = []
    want = ((cfg.USE_LGB and HAVE_LGB) or (cfg.USE_XGB and HAVE_XGB)
            or (cfg.USE_CAT and HAVE_CAT))
    if not want:
        print("[tree] no tree libraries available -> skipping tree legs.")
        return legs

    print("[feat] building enriched tabular features ...")
    X_tr = tabular_features(smiles, cfg)
    X_te = tabular_features(uniq, cfg)

    if cfg.USE_LGB and HAVE_LGB:                       # LightGBM: CPU (fast, reliable)
        legs.append(("lgb", *_leg_with_fallback(
            cfg, X_tr, X_te, y_all, folds,
            None, lambda: lgb.LGBMRegressor(**cfg.LGB_PARAMS), "lgb")))
    if cfg.USE_XGB and HAVE_XGB:                       # XGBoost: GPU via device="cuda"
        legs.append(("xgb", *_leg_with_fallback(
            cfg, X_tr, X_te, y_all, folds,
            lambda: xgb.XGBRegressor(**{**cfg.XGB_PARAMS, "device": "cuda"}),
            lambda: xgb.XGBRegressor(**cfg.XGB_PARAMS), "xgb")))
    if cfg.USE_CAT and HAVE_CAT:                       # CatBoost: GPU via task_type
        legs.append(("cat", *_leg_with_fallback(
            cfg, X_tr, X_te, y_all, folds,
            lambda: CatBoostRegressor(**{**cfg.CAT_PARAMS, "task_type": "GPU", "devices": "0"}),
            lambda: CatBoostRegressor(**cfg.CAT_PARAMS), "cat")))
    return legs


# =============================================================================
# SECTION 10: STACKING (per-target NNLS meta-learner over all legs)
# =============================================================================
def _fit_stack(P, y):
    """NNLS weights + intercept on centred OOF preds; uniform if degenerate."""
    k = P.shape[1]
    if (not HAVE_SCIPY) or k == 1 or len(y) < 5:
        return np.ones(k) / k, 0.0
    Pm = P.mean(0); ym = y.mean()
    w, _ = nnls(P - Pm, y - ym)
    if w.sum() <= 1e-8:
        return np.ones(k) / k, 0.0
    return w, float(ym - Pm @ w)


def stack_ensemble(cfg, y_all, legs, folds=None):
    """
    Per target, fit non-negative weights + intercept on the legs' OOF preds via
    NNLS (least-squares == maximizing R^2). Robust: non-negative weights avoid
    wild extrapolation; the intercept absorbs any global bias. Falls back to a
    simple average if scipy is unavailable or only one leg exists.
    Returns final_oof [N,2], final_test [U,2], info dict.
    """
    names = [n for n, _, _ in legs]
    U = legs[0][2].shape[0]
    final_oof = np.zeros((y_all.shape[0], cfg.N_TARGETS), dtype=np.float64)
    final_test = np.zeros((U, cfg.N_TARGETS), dtype=np.float64)
    info = {}

    for i, t in enumerate(cfg.TARGETS):
        P = np.column_stack([oof[:, i] for _, oof, _ in legs])   # [N,k]
        T = np.column_stack([tst[:, i] for _, _, tst in legs])   # [U,k]
        y = y_all[:, i]
        fit = np.isfinite(y) & np.all(np.isfinite(P), axis=1)

        w, b = _fit_stack(P[fit], y[fit])
        final_oof[:, i] = P @ w + b
        final_test[:, i] = T @ w + b
        r = r2_score_np(y, final_oof[:, i])

        # The weights above were fitted on the very OOF rows they're scored on,
        # so `r` is slightly optimistic. Cross-fit them (fit on other folds,
        # score this fold) for the number to report.
        r_cv = np.nan
        if folds is not None:
            cv_pred = np.full_like(y, np.nan, dtype=np.float64)
            for f in np.unique(folds):
                tr = fit & (folds != f)
                te = folds == f
                wf, bf = _fit_stack(P[tr], y[tr])
                cv_pred[te] = P[te] @ wf + bf
            r_cv = r2_score_np(y, cv_pred)

        info[t] = {"weights": dict(zip(names, np.round(w, 3))), "intercept": round(float(b), 3),
                   "r2": r, "r2_crossfit": r_cv}
        wstr = ", ".join(f"{n}:{wi:.2f}" for n, wi in zip(names, w))
        print(f"[stack] {t}: R2={r:.4f} (cross-fitted {r_cv:.4f})  ({wstr}; b={b:.2f})")

    total, per = mean_r2(y_all, final_oof)
    print("=" * 60)
    print(f"[STACK OOF] MEAN R2: {total:.4f}  {per}")
    print("=" * 60)
    return final_oof, final_test, info


# =============================================================================
# SECTION 11: INFERENCE & SUBMISSION FORMATTING (WIDE -> LONG)
# =============================================================================
def write_submission(cfg, test, uniq, wide_pred):
    """Un-melt wide [U, N_TARGETS] preds back to the long (id, target) format."""
    lut = {s: p for s, p in zip(uniq, wide_pred)}
    t_idx = {t: i for i, t in enumerate(cfg.TARGETS)}
    test = test.copy()
    test["target"] = [lut[s][t_idx[tt]]
                      for s, tt in zip(test["smiles"], test["target_type"])]

    sub = test[["id", "target"]]
    # sample_submission.csv is a 10-row FORMAT example, NOT the id list.
    assert len(sub) == len(test) and sub["target"].notna().all(), \
        "Submission must have one non-null prediction per test row!"
    sub.to_csv("submission.csv", index=False)
    print(f"[infer] submission.csv written ({len(sub)} rows)")
    print(sub.head())
    return sub


# =============================================================================
# SECTION 12: RESULTS LOGGING (append one row per run to results.csv)
# =============================================================================
def fold_spread(y_all, oof, folds, n_folds):
    per_fold = []
    for f in range(n_folds):
        m = folds == f
        if m.sum() > 1:
            r, _ = mean_r2(y_all[m], oof[m])
            if np.isfinite(r):
                per_fold.append(r)
    if not per_fold:
        return np.nan, np.nan
    return float(min(per_fold)), float(max(per_fold))


def log_results(cfg, y_all, folds, leg_oofs, final_oof, stack_info,
                runtime_s, path="results.csv"):
    """Append config + every leg's OOF R2 + stacked R2 + fold spread + runtime."""
    def m_of(oof):
        if oof is None:
            return ""
        return round(mean_r2(y_all, oof)[0], 5)

    _, stack_per = mean_r2(y_all, final_oof)
    lo, hi = fold_spread(y_all, final_oof, folds, cfg.N_FOLDS)

    def wstr(t):
        if not stack_info or t not in stack_info:
            return ""
        return ";".join(f"{n}:{w}" for n, w in stack_info[t]["weights"].items())

    row = {
        "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stack_R2_mean": round(mean_r2(y_all, final_oof)[0], 5),
        "stack_R2_tg":   round(stack_per.get(cfg.TARGETS[0], np.nan), 5),
        "stack_R2_egc":  round(stack_per.get(cfg.TARGETS[1], np.nan), 5),
        "stack_R2_crossfit": round(float(np.nanmean([v.get("r2_crossfit", np.nan)
                                    for v in (stack_info or {}).values()] or [np.nan])), 5)
                             if stack_info else "",
        # per-leg OOF mean R2 (blank if that leg wasn't run)
        "gnn_mt_R2":     m_of(leg_oofs.get("gnn_mt")),
        "gnn_st_R2":     m_of(leg_oofs.get("gnn_st")),
        "lgb_R2":        m_of(leg_oofs.get("lgb")),
        "xgb_R2":        m_of(leg_oofs.get("xgb")),
        "cat_R2":        m_of(leg_oofs.get("cat")),
        "stack_w_tg":    wstr(cfg.TARGETS[0]),
        "stack_w_egc":   wstr(cfg.TARGETS[1]),
        "fold_R2_min":   round(lo, 4) if np.isfinite(lo) else "",
        "fold_R2_max":   round(hi, 4) if np.isfinite(hi) else "",
        # --- config snapshot ---
        "cv_type":       cfg.CV_TYPE,
        "gnn_variants":  "|".join(cfg.GNN_VARIANTS),
        "tta":           cfg.TTA,
        "huber_delta":   cfg.HUBER_DELTA,
        "depth":         cfg.DEPTH,
        "hidden":        cfg.HIDDEN,
        "dropout":       cfg.DROPOUT,
        "lr":            cfg.LR,
        "epochs":        cfg.EPOCHS,
        "patience":      cfg.PATIENCE,
        "n_folds":       cfg.N_FOLDS,
        "n_seeds":       cfg.N_SEEDS,
        "fp_bits":       cfg.FP_BITS,
        "avalon_bits":   cfg.AVALON_BITS if HAVE_AVALON else 0,
        "debug":         cfg.DEBUG,
        "runtime_min":   round(runtime_s / 60.0, 1),
    }
    df = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)
    print(f"[log] appended run to {path}  (stack_R2_mean={row['stack_R2_mean']}, "
          f"fold spread {row['fold_R2_min']}..{row['fold_R2_max']}, "
          f"{row['runtime_min']} min)")


# =============================================================================
# SECTION 13: MAIN
# =============================================================================
def parse_args(cfg):
    """Optional CLI overrides. parse_known_args so Jupyter's own argv is ignored."""
    import argparse
    ap = argparse.ArgumentParser(description="AISEHack 2026 polymer Tg/Egc pipeline")
    ap.add_argument("--data-dir", help="folder with train.csv and test.csv")
    ap.add_argument("--debug", action="store_true", help="tiny fast smoke run")
    ap.add_argument("--cv", choices=["scaffold", "random"])
    args, _ = ap.parse_known_args()
    if args.data_dir:
        cfg.DATA_DIR = args.data_dir
    if args.debug:
        cfg.DEBUG = True
    if args.cv:
        cfg.CV_TYPE = args.cv


def main():
    cfg = CFG
    parse_args(cfg)
    t_start = time.time()
    if cfg.DEBUG:
        cfg.EPOCHS, cfg.N_SEEDS, cfg.PATIENCE, cfg.TTA = 3, 1, 3, 1
        cfg.XGB_PARAMS = {**cfg.XGB_PARAMS, "n_estimators": 60}
        cfg.CAT_PARAMS = {**cfg.CAT_PARAMS, "iterations": 60}
        cfg.LGB_PARAMS = {**cfg.LGB_PARAMS, "n_estimators": 60}
    seed_everything(cfg.BASE_SEED)
    print(f"[cfg] device={cfg.DEVICE}, gnn_variants={cfg.GNN_VARIANTS}, "
          f"legs: lgb={cfg.USE_LGB and HAVE_LGB} xgb={cfg.USE_XGB and HAVE_XGB} "
          f"cat={cfg.USE_CAT and HAVE_CAT}, gpu_trees={cfg.USE_GPU_TREES}, "
          f"tta={cfg.TTA}, scipy={HAVE_SCIPY}")
    print(f"[cfg] desc_dim={DESC_DIM}, atom_fdim={ATOM_FDIM}, bond_fdim={BOND_FDIM}, "
          f"maccs={HAVE_MACCS}, avalon={HAVE_AVALON}")

    # --- data + shared featurization --------------------------------------
    wide, test = load_data(cfg)
    smiles = wide["smiles"].tolist()
    y_all = wide[cfg.TARGETS].values.astype(np.float32)          # [N,2] with NaN
    print("[feat] building graphs + descriptors ...")
    graphs = [mol_to_graph(s, y) for s, y in zip(smiles, y_all)]
    desc_all = torch.cat([g.desc for g in graphs]).numpy()       # [N, DESC_DIM]
    folds = make_folds(cfg, smiles)

    uniq = test["smiles"].drop_duplicates().tolist()
    print(f"[infer] {len(test)} test rows, {len(uniq)} unique molecules")

    legs = []           # list of (name, oof[N,2], test[U,2])
    leg_oofs = {}       # name -> oof (for logging)

    # --- GNN legs (one per requested flavor) ------------------------------
    for vid, variant in enumerate(cfg.GNN_VARIANTS):
        mt = (variant == "multitask")
        name = "gnn_mt" if mt else "gnn_st"
        print(f"\n########## GNN leg: {variant} ##########")
        models, oof = run_gnn_cv(cfg, graphs, y_all, desc_all, folds, mt, vid, smiles)
        test_pred = predict_test_wide(cfg, models, uniq)
        legs.append((name, oof, test_pred))
        leg_oofs[name] = oof
        del models

    # --- tree legs --------------------------------------------------------
    print("\n########## Tree legs ##########")
    for name, oof, test_pred in build_tree_legs(cfg, smiles, uniq, y_all, folds):
        legs.append((name, oof, test_pred))
        leg_oofs[name] = oof

    # --- stack ------------------------------------------------------------
    print("\n########## Stacking ##########")
    if len(legs) == 1:
        print("[stack] single leg -> using it directly.")
        final_oof, final_test, stack_info = legs[0][1], legs[0][2], {}
    else:
        final_oof, final_test, stack_info = stack_ensemble(cfg, y_all, legs, folds)

    # --- persist OOF + submission + log -----------------------------------
    oof_df = wide[["smiles"]].copy()
    for i, t in enumerate(cfg.TARGETS):
        oof_df[f"oof_{t}"] = final_oof[:, i]
    oof_df.to_csv("oof_predictions.csv", index=False)

    write_submission(cfg, test, uniq, final_test)
    log_results(cfg, y_all, folds, leg_oofs, final_oof, stack_info,
                time.time() - t_start)


if __name__ == "__main__":
    main()
