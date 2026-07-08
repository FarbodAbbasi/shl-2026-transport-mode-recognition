import os
import time
import platform
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings("ignore")

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR  = Path(os.path.dirname(os.path.abspath(__file__)))
EMB_DIR   = DATA_DIR / "embeddings" / "moment"
OUT_DIR   = DATA_DIR

POSITIONS   = ["Bag", "Hips", "Torso"]
N_CLASSES   = 8
EMB_DIM     = 9 * 768      # 6912
HIDDEN      = 512
DROPOUT     = 0.4
NOISE_STD   = 0.005

SPLIT_RATIO = 0.20          # 80/20 split (consistent with LBX / PRIMUS)
RANDOM_SEED = 42

EPOCHS          = 200
EARLY_PATIENCE  = 30
BATCH_SIZE      = 1024
LR              = 1e-4
WD              = 1e-3
FOCAL_GAMMA     = 2.0
COSINE_T0       = 50
GRAD_CLIP       = 1.0

CKPT_PATH  = OUT_DIR / "moment-best_model.pt"
PREDS_PATH = OUT_DIR / "moment-test_predictions.txt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# FIX #3: reordered to match PRIMUS / LIMU-BERT scripts and the paper text
# (Bus before Car). This assumes those two are the correct raw-label order —
# double-check against the official SHL label legend before trusting per-class
# names in any script.
CLASS_NAMES = ["Still", "Walk", "Run", "Bike", "Bus", "Car", "Train", "Subway"]

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE INFO
# ─────────────────────────────────────────────────────────────────────────────

def get_compute_info():
    cpu    = platform.processor() or platform.machine() or "Unknown"
    n_cpu  = os.cpu_count() or "?"
    ram_gb = (psutil.virtual_memory().total / 1e9) if HAS_PSUTIL else "?"
    if torch.cuda.is_available():
        gpu     = torch.cuda.get_device_name(0)
        gpu_mem = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
    elif torch.backends.mps.is_available():
        gpu     = "Apple MPS (unified memory)"
        gpu_mem = "shared with RAM"
    else:
        gpu     = "None"
        gpu_mem = "-"
    return cpu, n_cpu, ram_gb, gpu, gpu_mem


# ─────────────────────────────────────────────────────────────────────────────
# MODEL  (aligned with LBX / PRIMUS structure — no MagCNN)
# ─────────────────────────────────────────────────────────────────────────────

class MomentClassifier(nn.Module):
    def __init__(self, emb_dim=EMB_DIM, hidden=HIDDEN, n_classes=N_CLASSES,
                 dropout=DROPOUT, noise_std=NOISE_STD):
        super().__init__()
        self.noise_std = noise_std
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# FOCAL LOSS  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma=FOCAL_GAMMA):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class EmbDataset(Dataset):
    def __init__(self, emb, labels=None):
        self.emb    = emb
        self.labels = labels

    def __len__(self): return len(self.emb)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.emb[idx].astype(np.float32))
        if self.labels is not None:
            return x, torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _load_split(split):
    """Load embeddings for all positions and reshape [N,9,768] → [N,6912]."""
    d      = EMB_DIR / split
    # FIX #1: raw labels.npy is 1-indexed (1..8), matching the PRIMUS / LIMU-BERT
    # scripts which do the same "-1" remap. The original code skipped this,
    # which shifted every class by one and silently dropped label 8 entirely.
    labels = (np.load(d / "labels.npy") - 1).astype(np.int64)
    embs   = []
    for pos in POSITIONS:
        raw = np.load(d / f"{pos}_emb.npy", mmap_mode="r")   # [N, 9, 768] f16
        embs.append(raw.reshape(len(raw), EMB_DIM).astype(np.float32))
    return np.concatenate(embs, axis=0), np.tile(labels, len(POSITIONS))


def load_test():
    raw = np.load(EMB_DIR / "test" / "test_emb.npy", mmap_mode="r")  # [N,9,768]
    return raw.reshape(len(raw), EMB_DIM).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_lbls = [], []

    for xb, yb in tqdm(loader, desc="    train", leave=False):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss   = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * len(yb)
        correct    += (logits.argmax(1) == yb).sum().item()
        total      += len(yb)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_lbls.append(yb.cpu().numpy())

    preds = np.concatenate(all_preds)
    lbls  = np.concatenate(all_lbls)
    # Use macro-F1 for tracking (matches original MOMENT training protocol)
    f1    = f1_score(lbls, preds, average="macro", zero_division=0)
    return total_loss / total, correct / total, f1


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_lbls = [], []

    for xb, yb in tqdm(loader, desc="    eval ", leave=False):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits  = model(xb)
        total_loss += criterion(logits, yb).item() * len(yb)
        correct    += (logits.argmax(1) == yb).sum().item()
        total      += len(yb)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_lbls.append(yb.cpu().numpy())

    preds = np.concatenate(all_preds)
    lbls  = np.concatenate(all_lbls)
    acc   = correct / total
    f1    = f1_score(lbls, preds, average="macro", zero_division=0)
    return total_loss / total, acc, f1, preds, lbls


@torch.no_grad()
def infer(model, emb_arr, batch=BATCH_SIZE):
    model.eval()
    preds = []
    for i in range(0, len(emb_arr), batch):
        xb = torch.from_numpy(emb_arr[i : i + batch]).to(DEVICE)
        preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def save_predictions(preds_0indexed, path):
    labels   = (preds_0indexed + 1).astype(np.int32)
    expanded = np.repeat(labels[:, None], 500, axis=1)
    np.savetxt(path, expanded, fmt="%d", delimiter=" ")
    print(f"  Saved → {path}  shape={expanded.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  MOMENT Phase 2 (Final) — Fixed 80/20 Split")
    print("=" * 70)
    print(f"  Device      : {DEVICE}")
    print(f"  Split       : 80% train / 20% val (stratified, random_state={RANDOM_SEED})")
    print(f"  Max epochs  : {EPOCHS}")
    print(f"  Patience    : {EARLY_PATIENCE}  |  LR: {LR}  |  Batch: {BATCH_SIZE}")
    print(f"  Model input : {EMB_DIM}")

    # ── Load data ──────────────────────────────────────────────────────────────
    print("\nLoading original train split ...")
    tr_emb, tr_lbl = _load_split("train")
    print(f"  {len(tr_lbl):,} samples")

    print("Loading original val split ...")
    vl_emb, vl_lbl = _load_split("val")
    print(f"  {len(vl_lbl):,} samples")

    emb_all = np.concatenate([tr_emb, vl_emb], axis=0)
    lbl_all = np.concatenate([tr_lbl, vl_lbl], axis=0)
    print(f"  Combined: {len(lbl_all):,} samples")

    # FIX #1 (diagnostic): show the label distribution right after the -1 remap
    # so a bad remap is caught immediately instead of downstream in
    # classification_report.
    vals, counts = np.unique(lbl_all, return_counts=True)
    print(f"  Label distribution (0-indexed): {dict(zip(vals.tolist(), counts.tolist()))}")

    # FIX #2: this used to silently drop an entire class (label 8, since the
    # unfixed code compared un-remapped 1..8 labels against `< N_CLASSES`).
    # Now that labels are correctly remapped to 0..7 above, this should find
    # nothing to remove — if it does, something upstream is genuinely wrong,
    # so we print exactly what was found instead of a generic "null" message.
    valid = (lbl_all >= 0) & (lbl_all < N_CLASSES)
    n_bad = (~valid).sum()
    if n_bad > 0:
        bad_vals, bad_counts = np.unique(lbl_all[~valid], return_counts=True)
        print(f"  WARNING: {n_bad:,} out-of-range labels found after remap: "
              f"{dict(zip(bad_vals.tolist(), bad_counts.tolist()))}")
        emb_all = emb_all[valid]
        lbl_all = lbl_all[valid]
    else:
        print("  Label check OK — all labels in [0, 7], no samples removed")

    n_params = sum(p.numel() for p in MomentClassifier().parameters())
    print(f"  Trainable params: {n_params:,}\n")

    # ── 80/20 stratified split ────────────────────────────────────────────────
    tr_idx, vl_idx = train_test_split(
        np.arange(len(lbl_all)),
        test_size=SPLIT_RATIO, stratify=lbl_all, random_state=RANDOM_SEED)

    print(f"\n{'─' * 70}")
    print(f"  Fixed 80/20   train={len(tr_idx):,}  val={len(vl_idx):,}")
    print(f"{'─' * 70}")

    # Normalise with training-partition statistics
    tr_emb_s = emb_all[tr_idx]
    mu = tr_emb_s.mean(axis=0, keepdims=False)
    sd = tr_emb_s.std(axis=0, keepdims=False)
    sd[sd < 1e-6] = 1.0

    def norm(arr): return ((arr - mu) / sd).astype(np.float32)

    tr_emb_n = norm(emb_all[tr_idx])
    vl_emb_n = norm(emb_all[vl_idx])

    tr_lbl_s = lbl_all[tr_idx]
    vl_lbl_s = lbl_all[vl_idx]

    # Weighted sampler for class balance
    counts  = np.bincount(tr_lbl_s, minlength=N_CLASSES).astype(float)
    weights = torch.from_numpy((1.0 / np.maximum(counts, 1))[tr_lbl_s]).float()
    sampler = WeightedRandomSampler(weights, num_samples=len(weights),
                                    replacement=True)

    tr_loader = DataLoader(EmbDataset(tr_emb_n, tr_lbl_s),
                           batch_size=BATCH_SIZE, sampler=sampler, num_workers=0,
                           pin_memory=(DEVICE.type == "cuda"))
    vl_loader = DataLoader(EmbDataset(vl_emb_n, vl_lbl_s),
                           batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Training ──────────────────────────────────────────────────────────────
    model     = MomentClassifier().to(DEVICE)
    criterion = FocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=COSINE_T0, eta_min=1e-6)

    best_vl_f1  = -1.0
    no_improve  = 0
    n_epochs_run = 0

    hdr = (f"    {'Ep':>3}  {'TrLoss':>7}  {'VlLoss':>7}  "
           f"{'TrAcc':>6}  {'VlAcc':>6}  {'TrF1':>6}  {'VlF1':>6}  "
           f"{'LR':>8}  {'Pat':>6}")
    print(hdr)
    print("    " + "─" * (len(hdr) - 4))

    train_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc, tr_f1            = train_epoch(model, tr_loader, optimizer, criterion)
        vl_loss, vl_acc, vl_f1, _, _      = evaluate(model, vl_loader, criterion)
        scheduler.step()
        n_epochs_run = epoch
        lr_now = optimizer.param_groups[0]["lr"]

        flag = ""
        if vl_f1 > best_vl_f1:
            best_vl_f1 = vl_f1
            no_improve  = 0
            torch.save(model.state_dict(), CKPT_PATH)
            flag = "  ✓"
        else:
            no_improve += 1

        if epoch % 10 == 0 or no_improve == 0:
            print(f"    {epoch:3d}  {tr_loss:7.4f}  {vl_loss:7.4f}  "
                  f"{tr_acc:6.4f}  {vl_acc:6.4f}  {tr_f1:6.4f}  {vl_f1:6.4f}  "
                  f"{lr_now:.2e}  {no_improve:3}/{EARLY_PATIENCE}{flag}",
                  flush=True)

        if no_improve >= EARLY_PATIENCE:
            print(f"\n    Early stopping at epoch {epoch}")
            break

    total_train_time = time.time() - train_start
    print(f"\n  Training done — val MF1={best_vl_f1:.4f}  "
          f"time={total_train_time/60:.1f}min  epochs={n_epochs_run}")

    # ── Reload best model and evaluate ────────────────────────────────────────
    print(f"\nLoading best model (val MF1={best_vl_f1:.4f}) ...")
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE,
                                     weights_only=True))

    _, tr_acc_f, tr_f1_f, tr_p, tr_l = evaluate(model, tr_loader, criterion)
    _, vl_acc_f, vl_f1_f, vl_p, vl_l = evaluate(model, vl_loader, criterion)

    tr_report = classification_report(tr_l, tr_p, target_names=CLASS_NAMES,
                                       output_dict=True, zero_division=0)
    vl_report = classification_report(vl_l, vl_p, target_names=CLASS_NAMES,
                                       output_dict=True, zero_division=0)

    # ── Test inference + timing ────────────────────────────────────────────────
    print("Loading test embeddings ...")
    test_emb = norm(load_test())
    n_test   = len(test_emb)

    print("Measuring inference time ...")
    _ = infer(model, test_emb)          # warm-up
    inf_start  = time.time()
    test_preds = infer(model, test_emb)
    inf_time   = time.time() - inf_start
    us_per     = (inf_time / n_test) * 1e6

    save_predictions(test_preds, PREDS_PATH)

    model_size_mb = CKPT_PATH.stat().st_size / 1e6
    cpu_name, n_cpu, ram_gb, gpu_name, gpu_mem = get_compute_info()

    # ─────────────────────────────────────────────────────────────────────────
    # COMPREHENSIVE SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    W = 70
    print("\n" + "═" * W)
    print("  COMPREHENSIVE SUMMARY — MOMENT Phase 2  [Fixed 80/20 Split]")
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
    print(f"  │  Architecture     : Linear({EMB_DIM}→{HIDDEN})→LN→ReLU→Do({DROPOUT}) → "
          f"Linear({HIDDEN}→{HIDDEN//2})→LN→ReLU→Do({DROPOUT}) → Linear({HIDDEN//2}→{N_CLASSES})")
    print(f"  │  Trainable params : {n_params:,}")
    print(f"  │  Saved model size : {model_size_mb:.2f} MB  "
          f"({model_size_mb * 1024:.0f} KB)")
    print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n  ┌─ TRAINING ─────────────────────────────────────────────────┐")
    print(f"  │  Mode             : Fixed 80/20 Split")
    print(f"  │  Total time       : {total_train_time / 60:.1f} min")
    print(f"  │  Split            : 80/20 stratified  (random_state={RANDOM_SEED})")
    print(f"  │  Train / Val      : {len(tr_idx):,} / {len(vl_idx):,} samples")
    print(f"  │  Max epochs       : {EPOCHS}  (early stop patience={EARLY_PATIENCE})")
    print(f"  │  Epochs run       : {n_epochs_run}")
    print(  "  └───────────────────────────────────────────────────────────┘")

    gap = tr_acc_f - vl_acc_f
    print("\n  ┌─ FIXED SPLIT RESULTS ──────────────────────────────────────┐")
    print(f"  │  {'Split':>8}  {'Macro F1':>8}  {'Accuracy':>9}")
    print(f"  │  {'─' * 8}  {'─' * 8}  {'─' * 9}")
    print(f"  │  {'Train':>8}  {tr_f1_f:>8.4f}  {tr_acc_f:>9.4f}")
    print(f"  │  {'Val':>8}  {vl_f1_f:>8.4f}  {vl_acc_f:>9.4f}")
    print(f"  │  {'Gap':>8}  {'':>8}  {gap:>9.4f}  "
          f"{'✓' if gap <= 0.15 else '⚠ gap > 0.15'}")
    print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n  ┌─ PER-CLASS ON FIXED SPLIT ─────────────────────────────────┐")
    print(f"  │  {'Class':>8}  {'TrF1':>6}  {'TrRec':>6}  {'TrPre':>6}  "
          f"{'VlF1':>6}  {'VlRec':>6}  {'VlPre':>6}")
    print(f"  │  {'─' * 8}  {'─' * 6}  {'─' * 6}  {'─' * 6}  "
          f"{'─' * 6}  {'─' * 6}  {'─' * 6}")
    for cls in CLASS_NAMES:
        print(f"  │  {cls:>8}  "
              f"{tr_report[cls]['f1-score']:>6.3f}  "
              f"{tr_report[cls]['recall']:>6.3f}  "
              f"{tr_report[cls]['precision']:>6.3f}  "
              f"{vl_report[cls]['f1-score']:>6.3f}  "
              f"{vl_report[cls]['recall']:>6.3f}  "
              f"{vl_report[cls]['precision']:>6.3f}")
    print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n  ┌─ INFERENCE ────────────────────────────────────────────────┐")
    print(f"  │  Test samples      : {n_test:,}")
    print(f"  │  Total infer time  : {inf_time * 1000:.1f} ms")
    print(f"  │  Per-sample latency: {us_per:.2f} μs/sample")
    print(  "  └───────────────────────────────────────────────────────────┘")

    print("\n" + "═" * W)
    print(f"  Model  : moment-best_model.pt  ({model_size_mb:.2f} MB)")
    print(f"  Preds  : moment-test_predictions.txt")
    print("═" * W)


if __name__ == "__main__":
    main()