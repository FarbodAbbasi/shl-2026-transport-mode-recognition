import os
import time
import platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PRIMUS_DIR = os.path.join(BASE_DIR, "embeddings", "primus")
OUT_DIR    = BASE_DIR

# ── Training mode ─────────────────────────────────────────────────────────────
# True  → 5-fold stratified cross-validation
# False → fixed 80/20 stratified split on the combined train+val dataset
USE_KFOLD = False

POSITIONS = ["Bag", "Hips", "Torso"]
N_CLASSES  = 8
PRIMUS_DIM = 512
MAG_OUT    = 64
HC_DIM     = 49

N_FOLDS             = 5
EARLY_STOP_PATIENCE = 30

BATCH_SIZE       = 1024
EPOCHS           = 200
LR               = 1e-4
WEIGHT_DECAY     = 1e-3
DROPOUT          = 0.4
GRAD_CLIP        = 1.0
FOCAL_GAMMA      = 2.0
PRIMUS_NOISE_STD = 0.005

COSINE_T0   = 50
COSINE_MULT = 1

DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps"  if torch.backends.mps.is_available()
          else "cpu")

CLASS_NAMES = ["Still", "Walk", "Run", "Bike", "Bus", "Car", "Train", "Subway"]

HC_DIR = os.path.join(BASE_DIR, "embeddings", "limubert")


def _find_hc_dir():
    """Return the directory containing HC feature files ({pos}_hc.npy)."""
    return HC_DIR

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE INFO
# ─────────────────────────────────────────────────────────────────────────────

def get_compute_info():
    cpu = platform.processor() or platform.machine() or "Unknown"
    n_cpu = os.cpu_count() or "?"
    ram_gb = (psutil.virtual_memory().total / 1e9) if HAS_PSUTIL else "?"
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        gpu_mem = f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB"
    elif torch.backends.mps.is_available():
        gpu = "Apple MPS (unified memory)"
        gpu_mem = "shared with RAM"
    else:
        gpu = "None"
        gpu_mem = "-"
    return cpu, n_cpu, ram_gb, gpu, gpu_mem

# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class ArrayDataset(Dataset):
    def __init__(self, emb, mag, hc, labels=None):
        self.emb    = emb
        self.mag    = mag
        self.hc     = hc
        self.labels = labels

    def __len__(self): return len(self.emb)

    def __getitem__(self, idx):
        emb = torch.tensor(self.emb[idx], dtype=torch.float32)
        mag = torch.tensor(self.mag[idx], dtype=torch.float32)
        hc  = torch.tensor(self.hc[idx],  dtype=torch.float32)
        if self.labels is not None:
            return emb, mag, hc, torch.tensor(self.labels[idx], dtype=torch.long)
        return emb, mag, hc


class TestDataset(Dataset):
    def __init__(self, hc_mean, hc_std, hc_dir):
        pd = os.path.join(PRIMUS_DIR, "test")
        hd = os.path.join(hc_dir,    "test")
        self.emb = np.nan_to_num(np.load(os.path.join(pd, "test_primus_emb.npy")),
                                 nan=0.0, posinf=0.0, neginf=0.0)
        self.mag = np.nan_to_num(np.load(os.path.join(pd, "test_mag.npy")),
                                 nan=0.0, posinf=0.0, neginf=0.0)
        hc_raw   = np.nan_to_num(np.load(os.path.join(hd, "test_hc.npy")),
                                 nan=0.0, posinf=0.0, neginf=0.0)
        self.hc  = (hc_raw - hc_mean) / (hc_std + 1e-8)

    def __len__(self): return len(self.emb)

    def __getitem__(self, idx):
        return (torch.tensor(self.emb[idx], dtype=torch.float32),
                torch.tensor(self.mag[idx], dtype=torch.float32),
                torch.tensor(self.hc[idx],  dtype=torch.float32))

# ─────────────────────────────────────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        log_p  = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt     = log_pt.exp()
        return (-(1.0 - pt) ** self.gamma * log_pt).mean()

# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

class MagCNN(nn.Module):
    def __init__(self, out_dim=MAG_OUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3,  32, kernel_size=7, padding=3),
            nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, out_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_dim), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).squeeze(-1)


class TransportClassifier(nn.Module):
    def __init__(self, primus_dim=PRIMUS_DIM, mag_out=MAG_OUT, hc_dim=HC_DIM,
                 hidden=512, n_classes=N_CLASSES, dropout=DROPOUT,
                 noise_std=PRIMUS_NOISE_STD):
        super().__init__()
        self.noise_std = noise_std
        self.mag_cnn   = MagCNN(out_dim=mag_out)
        in_dim = primus_dim + mag_out + hc_dim   # 512+64+49=625
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, emb, mag, hc):
        if self.training and self.noise_std > 0:
            emb = emb + torch.randn_like(emb) * self.noise_std
        mag_feat = self.mag_cnn(mag)
        x        = torch.cat([emb, mag_feat, hc], dim=1)
        return self.classifier(x)

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total, skipped = 0.0, 0, 0, 0
    all_preds, all_lbls = [], []

    for emb, mag, hc, labels in tqdm(loader, desc="    train", leave=False):
        emb, mag, hc, labels = (emb.to(DEVICE), mag.to(DEVICE),
                                 hc.to(DEVICE),  labels.to(DEVICE))
        optimizer.zero_grad()
        logits = model(emb, mag, hc)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            skipped += 1; continue
        loss = criterion(logits, labels)
        if torch.isnan(loss) or torch.isinf(loss):
            skipped += 1; continue

        loss.backward()
        nan_grad = any(p.grad is not None and
                       (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                       for p in model.parameters() if p.requires_grad)
        if nan_grad:
            skipped += 1; optimizer.zero_grad(); continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_lbls.append(labels.cpu().numpy())

    if total == 0:
        return float('nan'), 0.0, 0.0, np.array([]), np.array([])
    preds = np.concatenate(all_preds)
    lbls  = np.concatenate(all_lbls)
    f1    = f1_score(lbls, preds, average="weighted", zero_division=0)
    return total_loss / total, correct / total, f1, preds, lbls


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total = 0.0, 0
    all_preds, all_lbls = [], []

    for emb, mag, hc, labels in tqdm(loader, desc="    eval ", leave=False):
        emb, mag, hc, labels_d = (emb.to(DEVICE), mag.to(DEVICE),
                                   hc.to(DEVICE),  labels.to(DEVICE))
        logits = model(emb, mag, hc)
        total_loss += criterion(logits, labels_d).item() * len(labels)
        total      += len(labels)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_lbls.append(labels.numpy())

    preds = np.concatenate(all_preds)
    lbls  = np.concatenate(all_lbls)
    acc   = (preds == lbls).mean()
    f1    = f1_score(lbls, preds, average="weighted", zero_division=0)
    return total_loss / total, acc, f1, preds, lbls


@torch.no_grad()
def predict(model, loader):
    model.eval()
    all_preds = []
    for emb, mag, hc in tqdm(loader, desc="    test ", leave=False):
        all_preds.append(
            model(emb.to(DEVICE), mag.to(DEVICE), hc.to(DEVICE))
            .argmax(1).cpu().numpy())
    return np.concatenate(all_preds)

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _load_split(split, hc_dir):
    pd = os.path.join(PRIMUS_DIR, split)
    hd = os.path.join(hc_dir,    split)
    labels = (np.load(os.path.join(pd, "labels.npy")) - 1).astype(np.int64)
    emb_list, mag_list, hc_list = [], [], []
    for pos in POSITIONS:
        emb_list.append(np.nan_to_num(
            np.load(os.path.join(pd, f"{pos}_primus_emb.npy")),
            nan=0.0, posinf=0.0, neginf=0.0))
        mag_list.append(np.nan_to_num(
            np.load(os.path.join(pd, f"{pos}_mag.npy")),
            nan=0.0, posinf=0.0, neginf=0.0))
        hc_raw = np.nan_to_num(
            np.load(os.path.join(hd, f"{pos}_hc.npy")),
            nan=0.0, posinf=0.0, neginf=0.0)
        if hc_raw.shape[1] != HC_DIM:
            raise ValueError(
                f"{split}/{pos}_hc.npy has {hc_raw.shape[1]} features "
                f"but HC_DIM={HC_DIM}. Re-run limubert-phase1-hc.py first.")
        hc_list.append(hc_raw)
    emb = np.concatenate(emb_list, axis=0)
    mag = np.concatenate(mag_list,  axis=0)
    hc  = np.concatenate(hc_list,   axis=0)
    lbl = np.tile(labels, len(POSITIONS))
    return emb, mag, hc, lbl


def build_data(hc_dir):
    print("Loading original train split...")
    tr_emb, tr_mag, tr_hc, tr_lbl = _load_split("train", hc_dir)
    print(f"  {len(tr_lbl):,} samples")

    print("Loading original val split...")
    vl_emb, vl_mag, vl_hc, vl_lbl = _load_split("val", hc_dir)
    print(f"  {len(vl_lbl):,} samples")

    emb_all = np.concatenate([tr_emb, vl_emb], axis=0)
    mag_all = np.concatenate([tr_mag, vl_mag],  axis=0)
    hc_all  = np.concatenate([tr_hc,  vl_hc],   axis=0)
    lbl_all = np.concatenate([tr_lbl, vl_lbl],  axis=0)
    print(f"  Combined: {len(lbl_all):,} samples")

    return (emb_all, mag_all, hc_all, lbl_all,
            tr_emb, tr_mag, tr_hc, tr_lbl,
            vl_emb, vl_mag, vl_hc, vl_lbl)

# ─────────────────────────────────────────────────────────────────────────────
# SAVE PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────

def save_predictions(preds_0indexed, path):
    labels   = (preds_0indexed + 1).astype(np.int32)
    expanded = np.repeat(labels[:, None], 500, axis=1)
    np.savetxt(path, expanded, fmt="%d", delimiter=" ")
    print(f"  Saved → {path}  shape={expanded.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    mode_str = "5-Fold Stratified CV" if USE_KFOLD else "Fixed 80/20 Split"
    print("=" * 70)
    print(f"  PRIMUS Phase 2 — {mode_str}")
    print("=" * 70)
    print(f"  Device      : {DEVICE}")
    print(f"  Mode        : {mode_str}")
    if USE_KFOLD:
        print(f"  Folds       : {N_FOLDS}  |  Max epochs/fold: {EPOCHS}")
    else:
        print(f"  Split       : 80% train / 20% val (stratified, random_state=42)")
        print(f"  Max epochs  : {EPOCHS}")
    print(f"  Patience    : {EARLY_STOP_PATIENCE}  |  LR: {LR}  |  Batch: {BATCH_SIZE}")
    print(f"  Model input : {PRIMUS_DIM}+{MAG_OUT}+{HC_DIM} = {PRIMUS_DIM+MAG_OUT+HC_DIM}")

    hc_dir = _find_hc_dir()
    print(f"  HC dir      : {hc_dir}")

    (emb_all, mag_all, hc_all, lbl_all,
     tr_emb, tr_mag, tr_hc, tr_lbl,
     vl_emb, vl_mag, vl_hc, vl_lbl) = build_data(hc_dir)

    _tmp = TransportClassifier().to(DEVICE)
    n_params = sum(p.numel() for p in _tmp.parameters() if p.requires_grad)
    del _tmp
    print(f"  Trainable params: {n_params:,}\n")

    criterion         = FocalLoss(gamma=FOCAL_GAMMA)
    ckpt_path         = os.path.join(OUT_DIR, "best_model_primus.pt")
    fold_results      = []
    best_val_f1       = -1.0
    best_hc_mean      = None
    best_hc_std       = None
    fixed_tr_idx      = None   # set only in fixed-split mode
    fixed_vl_idx      = None
    total_train_start = time.time()

    # ── shared single-run helper ──────────────────────────────────────────────
    def _run_one(run_label, tr_idx, vl_idx, fold_ckpt):
        nonlocal best_val_f1, best_hc_mean, best_hc_std

        hc_tr_raw = hc_all[tr_idx]
        hc_mean   = hc_tr_raw.mean(axis=0)
        hc_std    = hc_tr_raw.std(axis=0)
        hc_tr     = (hc_tr_raw        - hc_mean) / (hc_std + 1e-8)
        hc_vl     = (hc_all[vl_idx]   - hc_mean) / (hc_std + 1e-8)

        counts  = np.bincount(lbl_all[tr_idx], minlength=N_CLASSES)
        w       = 1.0 / counts[lbl_all[tr_idx]]
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)

        tr_ds = ArrayDataset(emb_all[tr_idx], mag_all[tr_idx], hc_tr, lbl_all[tr_idx])
        vl_ds = ArrayDataset(emb_all[vl_idx], mag_all[vl_idx], hc_vl, lbl_all[vl_idx])
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=sampler,
                               num_workers=0, pin_memory=(DEVICE == "cuda"))
        vl_loader = DataLoader(vl_ds, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=0)

        model     = TransportClassifier().to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                      weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=COSINE_T0, T_mult=COSINE_MULT, eta_min=1e-6)

        best_run_f1  = 0.0
        no_improve   = 0
        epoch_times  = []

        hdr = (f"    {'Ep':>3}  {'TrLoss':>7}  {'VlLoss':>7}  "
               f"{'TrAcc':>6}  {'VlAcc':>6}  {'TrF1':>6}  {'VlF1':>6}  "
               f"{'LR':>8}  {'Pat':>6}")
        print(hdr)
        print("    " + "─" * (len(hdr) - 4))

        run_start = time.time()
        for epoch in range(1, EPOCHS + 1):
            ep_t = time.time()
            tr_loss, tr_acc, tr_f1, _, _ = train_epoch(model, tr_loader,
                                                        optimizer, criterion)
            vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, vl_loader, criterion)
            scheduler.step()
            epoch_times.append(time.time() - ep_t)
            lr_now = optimizer.param_groups[0]['lr']

            flag = ""
            if vl_f1 > best_run_f1:
                best_run_f1 = vl_f1
                no_improve  = 0
                torch.save(model.state_dict(), fold_ckpt)
                flag = "  ✓"
            else:
                no_improve += 1

            if epoch % 10 == 0 or no_improve == 0:
                print(f"    {epoch:3d}  {tr_loss:7.4f}  {vl_loss:7.4f}  "
                      f"{tr_acc:6.4f}  {vl_acc:6.4f}  {tr_f1:6.4f}  {vl_f1:6.4f}  "
                      f"{lr_now:.2e}  {no_improve:3}/{EARLY_STOP_PATIENCE}{flag}")

            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"\n    Early stopping at epoch {epoch}")
                break

        run_time = time.time() - run_start

        model.load_state_dict(torch.load(fold_ckpt, map_location=DEVICE,
                                          weights_only=True))
        _, tr_acc_f, tr_f1_f, tr_p, tr_l = evaluate(model, tr_loader, criterion)
        _, vl_acc_f, vl_f1_f, vl_p, vl_l = evaluate(model, vl_loader, criterion)

        tr_report = classification_report(tr_l, tr_p, target_names=CLASS_NAMES,
                                           output_dict=True, zero_division=0)
        vl_report = classification_report(vl_l, vl_p, target_names=CLASS_NAMES,
                                           output_dict=True, zero_division=0)

        result = {
            "fold"      : run_label,
            "tr_f1"     : tr_f1_f,
            "tr_acc"    : tr_acc_f,
            "vl_f1"     : vl_f1_f,
            "vl_acc"    : vl_acc_f,
            "tr_report" : tr_report,
            "vl_report" : vl_report,
            "epochs"    : len(epoch_times),
            "fold_time" : run_time,
            "hc_mean"   : hc_mean,
            "hc_std"    : hc_std,
            "fold_ckpt" : fold_ckpt,
        }
        fold_results.append(result)

        if vl_f1_f > best_val_f1:
            best_val_f1  = vl_f1_f
            best_hc_mean = hc_mean
            best_hc_std  = hc_std
            model.load_state_dict(torch.load(fold_ckpt, map_location=DEVICE,
                                              weights_only=True))
            torch.save(model.state_dict(), ckpt_path)

        return result

    # ── TRAINING ──────────────────────────────────────────────────────────────
    if USE_KFOLD:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        for fold, (tr_idx, vl_idx) in enumerate(skf.split(emb_all, lbl_all), 1):
            print(f"\n{'─'*70}")
            print(f"  FOLD {fold}/{N_FOLDS}   "
                  f"train={len(tr_idx):,}  val={len(vl_idx):,}")
            print(f"{'─'*70}")
            fold_ckpt = os.path.join(OUT_DIR, f"_fold{fold}_primus_tmp.pt")
            result = _run_one(fold, tr_idx, vl_idx, fold_ckpt)
            print(f"\n  Fold {fold} done — val F1={result['vl_f1']:.4f}  "
                  f"val acc={result['vl_acc']:.4f}  "
                  f"time={result['fold_time']/60:.1f}min  epochs={result['epochs']}")
    else:
        from sklearn.model_selection import train_test_split as _tts
        fixed_tr_idx, fixed_vl_idx = _tts(
            np.arange(len(lbl_all)), test_size=0.2,
            stratify=lbl_all, random_state=42)
        print(f"\n{'─'*70}")
        print(f"  Fixed 80/20   train={len(fixed_tr_idx):,}  val={len(fixed_vl_idx):,}")
        print(f"{'─'*70}")
        fold_ckpt = os.path.join(OUT_DIR, "_fixed_primus_tmp.pt")
        result = _run_one("fixed", fixed_tr_idx, fixed_vl_idx, fold_ckpt)
        print(f"\n  Training done — val F1={result['vl_f1']:.4f}  "
              f"val acc={result['vl_acc']:.4f}  "
              f"time={result['fold_time']/60:.1f}min  epochs={result['epochs']}")

    total_train_time = time.time() - total_train_start

    # Clean up temp checkpoints
    for r in fold_results:
        if os.path.exists(r["fold_ckpt"]):
            os.remove(r["fold_ckpt"])

    # ── Load best model ────────────────────────────────────────────────────────
    if USE_KFOLD:
        best_fold_num = max(fold_results, key=lambda x: x["vl_f1"])["fold"]
        print(f"\n\nLoading best model (fold {best_fold_num}, "
              f"val F1={best_val_f1:.4f})...")
    else:
        print(f"\n\nLoading best model (val F1={best_val_f1:.4f})...")
    best_model = TransportClassifier().to(DEVICE)
    best_model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE,
                                           weights_only=True))

    def _norm_hc(hc): return (hc - best_hc_mean) / (best_hc_std + 1e-8)

    # ── Original-split eval (kfold only — in fixed mode the original val data
    #    is part of training, so evaluating on it would be misleading) ──────────
    otr_f1 = otr_acc = ovl_f1 = ovl_acc = None
    otr_report = ovl_report = None
    if USE_KFOLD:
        orig_tr_loader = DataLoader(
            ArrayDataset(tr_emb, tr_mag, _norm_hc(tr_hc), tr_lbl),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        orig_vl_loader = DataLoader(
            ArrayDataset(vl_emb, vl_mag, _norm_hc(vl_hc), vl_lbl),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        print("Evaluating on original splits...")
        _, otr_acc, otr_f1, otr_p, otr_l = evaluate(best_model, orig_tr_loader,
                                                      criterion)
        _, ovl_acc, ovl_f1, ovl_p, ovl_l = evaluate(best_model, orig_vl_loader,
                                                      criterion)
        otr_report = classification_report(otr_l, otr_p, target_names=CLASS_NAMES,
                                            output_dict=True, zero_division=0)
        ovl_report = classification_report(ovl_l, ovl_p, target_names=CLASS_NAMES,
                                            output_dict=True, zero_division=0)

    # ── Test predictions + inference timing ───────────────────────────────────
    test_ds     = TestDataset(best_hc_mean, best_hc_std, hc_dir)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0)
    n_test = len(test_ds)

    print("Measuring inference time...")
    _ = predict(best_model, test_loader)   # warm-up
    inf_start  = time.time()
    test_preds = predict(best_model, test_loader)
    inf_time   = time.time() - inf_start
    us_per_sample = (inf_time / n_test) * 1e6

    save_predictions(test_preds, os.path.join(OUT_DIR, "test_predictions_primus.txt"))

    model_size_mb = os.path.getsize(ckpt_path) / 1e6
    cpu_name, n_cpu, ram_gb, gpu_name, gpu_mem = get_compute_info()

    # ─────────────────────────────────────────────────────────────────────────
    # COMPREHENSIVE SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    W = 70
    print("\n" + "═" * W)
    print(f"  COMPREHENSIVE SUMMARY — PRIMUS Phase 2  [{mode_str}]")
    print("═" * W)

    print("\n  ┌─ COMPUTING RESOURCES ─────────────────────────────────────┐")
    print(f"  │  CPU    : {cpu_name[:50]}")
    print(f"  │  Cores  : {n_cpu}")
    ram_str = f"{ram_gb:.1f} GB" if isinstance(ram_gb, float) else str(ram_gb)
    print(f"  │  RAM    : {ram_str}")
    print(f"  │  GPU    : {gpu_name}")
    print(f"  │  VRAM   : {gpu_mem}")
    print(f"  │  Device : {DEVICE}")
    print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n  ┌─ MODEL ────────────────────────────────────────────────────┐")
    print(f"  │  Architecture     : {PRIMUS_DIM}+{MAG_OUT}+{HC_DIM}→512→256→{N_CLASSES}")
    print(f"  │  Trainable params : {n_params:,}")
    print(f"  │  Saved model size : {model_size_mb:.2f} MB  ({model_size_mb*1024:.0f} KB)")
    print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n  ┌─ TRAINING ─────────────────────────────────────────────────┐")
    print(f"  │  Mode             : {mode_str}")
    print(f"  │  Total time       : {total_train_time/60:.1f} min")
    if USE_KFOLD:
        print(f"  │  Folds            : {N_FOLDS}  (stratified, shuffle=True)")
        print(f"  │  Max epochs/fold  : {EPOCHS}  (early stop patience={EARLY_STOP_PATIENCE})")
        avg_ep_t = np.mean([r["fold_time"] / r["epochs"] for r in fold_results])
        print(f"  │  Avg epoch time   : {avg_ep_t:.1f} s")
    else:
        r0 = fold_results[0]
        print(f"  │  Split            : 80/20 stratified  (random_state=42)")
        print(f"  │  Train / Val      : {len(fixed_tr_idx):,} / {len(fixed_vl_idx):,} samples")
        print(f"  │  Max epochs       : {EPOCHS}  (early stop patience={EARLY_STOP_PATIENCE})")
        print(f"  │  Epochs run       : {r0['epochs']}")
    print(  "  └───────────────────────────────────────────────────────────┘")

    if USE_KFOLD:
        print("\n  ┌─ K-FOLD RESULTS ───────────────────────────────────────────┐")
        print(f"  │  {'Fold':>4}  {'TrF1':>6}  {'TrAcc':>6}  {'VlF1':>6}  {'VlAcc':>6}  {'Epochs':>6}")
        print(f"  │  {'─'*4}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}")
        for r in fold_results:
            print(f"  │  {r['fold']:>4}  {r['tr_f1']:>6.4f}  {r['tr_acc']:>6.4f}  "
                  f"{r['vl_f1']:>6.4f}  {r['vl_acc']:>6.4f}  {r['epochs']:>6}")
        mean_tr_f1  = np.mean([r["tr_f1"]  for r in fold_results])
        mean_tr_acc = np.mean([r["tr_acc"] for r in fold_results])
        mean_vl_f1  = np.mean([r["vl_f1"]  for r in fold_results])
        mean_vl_acc = np.mean([r["vl_acc"] for r in fold_results])
        print(f"  │  {'─'*4}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}")
        print(f"  │  {'Mean':>4}  {mean_tr_f1:>6.4f}  {mean_tr_acc:>6.4f}  "
              f"{mean_vl_f1:>6.4f}  {mean_vl_acc:>6.4f}")
        print(  "  └───────────────────────────────────────────────────────────┘")

        print("\n  ┌─ PER-CLASS (averaged across folds) ───────────────────────┐")
        print(f"  │  {'Class':>8}  {'TrF1':>6}  {'TrRec':>6}  {'TrPre':>6}  "
              f"{'VlF1':>6}  {'VlRec':>6}  {'VlPre':>6}")
        print(f"  │  {'─'*8}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}")
        for cls in CLASS_NAMES:
            tr_f1c = np.mean([r["tr_report"][cls]["f1-score"]  for r in fold_results])
            tr_rec = np.mean([r["tr_report"][cls]["recall"]    for r in fold_results])
            tr_pre = np.mean([r["tr_report"][cls]["precision"] for r in fold_results])
            vl_f1c = np.mean([r["vl_report"][cls]["f1-score"]  for r in fold_results])
            vl_rec = np.mean([r["vl_report"][cls]["recall"]    for r in fold_results])
            vl_pre = np.mean([r["vl_report"][cls]["precision"] for r in fold_results])
            print(f"  │  {cls:>8}  {tr_f1c:>6.3f}  {tr_rec:>6.3f}  {tr_pre:>6.3f}  "
                  f"{vl_f1c:>6.3f}  {vl_rec:>6.3f}  {vl_pre:>6.3f}")
        print(  "  └───────────────────────────────────────────────────────────┘")

        print("\n  ┌─ ORIGINAL SPLIT RESULTS (best fold model) ────────────────┐")
        print(f"  │  {'Split':>14}  {'Weighted F1':>11}  {'Accuracy':>9}")
        print(f"  │  {'─'*14}  {'─'*11}  {'─'*9}")
        print(f"  │  {'Original Train':>14}  {otr_f1:>11.4f}  {otr_acc:>9.4f}")
        print(f"  │  {'Original Val':>14}  {ovl_f1:>11.4f}  {ovl_acc:>9.4f}")
        gap = otr_acc - ovl_acc
        print(f"  │  {'Gap':>14}  {'':>11}  {gap:>9.4f}  "
              f"{'✓' if gap <= 0.15 else '⚠ gap > 0.15'}")
        print(  "  └───────────────────────────────────────────────────────────┘")

        print("\n  ┌─ PER-CLASS ON ORIGINAL SPLITS (best fold model) ──────────┐")
        print(f"  │  {'Class':>8}  {'TrF1':>6}  {'TrRec':>6}  {'TrPre':>6}  "
              f"{'VlF1':>6}  {'VlRec':>6}  {'VlPre':>6}")
        print(f"  │  {'─'*8}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}")
        for cls in CLASS_NAMES:
            print(f"  │  {cls:>8}  "
                  f"{otr_report[cls]['f1-score']:>6.3f}  "
                  f"{otr_report[cls]['recall']:>6.3f}  "
                  f"{otr_report[cls]['precision']:>6.3f}  "
                  f"{ovl_report[cls]['f1-score']:>6.3f}  "
                  f"{ovl_report[cls]['recall']:>6.3f}  "
                  f"{ovl_report[cls]['precision']:>6.3f}")
        print(  "  └───────────────────────────────────────────────────────────┘")

    else:
        r0 = fold_results[0]
        print("\n  ┌─ FIXED SPLIT RESULTS ──────────────────────────────────────┐")
        print(f"  │  {'Split':>8}  {'Weighted F1':>11}  {'Accuracy':>9}")
        print(f"  │  {'─'*8}  {'─'*11}  {'─'*9}")
        print(f"  │  {'Train':>8}  {r0['tr_f1']:>11.4f}  {r0['tr_acc']:>9.4f}")
        print(f"  │  {'Val':>8}  {r0['vl_f1']:>11.4f}  {r0['vl_acc']:>9.4f}")
        gap = r0['tr_acc'] - r0['vl_acc']
        print(f"  │  {'Gap':>8}  {'':>11}  {gap:>9.4f}  "
              f"{'✓' if gap <= 0.15 else '⚠ gap > 0.15'}")
        print(  "  └───────────────────────────────────────────────────────────┘")

        print("\n  ┌─ PER-CLASS ON FIXED SPLIT ─────────────────────────────────┐")
        print(f"  │  {'Class':>8}  {'TrF1':>6}  {'TrRec':>6}  {'TrPre':>6}  "
              f"{'VlF1':>6}  {'VlRec':>6}  {'VlPre':>6}")
        print(f"  │  {'─'*8}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}")
        for cls in CLASS_NAMES:
            print(f"  │  {cls:>8}  "
                  f"{r0['tr_report'][cls]['f1-score']:>6.3f}  "
                  f"{r0['tr_report'][cls]['recall']:>6.3f}  "
                  f"{r0['tr_report'][cls]['precision']:>6.3f}  "
                  f"{r0['vl_report'][cls]['f1-score']:>6.3f}  "
                  f"{r0['vl_report'][cls]['recall']:>6.3f}  "
                  f"{r0['vl_report'][cls]['precision']:>6.3f}")
        print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n  ┌─ INFERENCE ────────────────────────────────────────────────┐")
    print(f"  │  Test samples      : {n_test:,}")
    print(f"  │  Total infer time  : {inf_time*1000:.1f} ms")
    print(f"  │  Per-sample latency: {us_per_sample:.2f} μs/sample")
    print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n" + "═" * W)
    print(f"  Model  : best_model_primus.pt  ({model_size_mb:.2f} MB)")
    print(f"  Preds  : test_predictions_primus.txt")
    print("═" * W)


if __name__ == "__main__":
    main()
