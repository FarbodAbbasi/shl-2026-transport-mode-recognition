import os
import gc
import time
import zipfile
import warnings
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR   = Path(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = DATA_DIR / "embeddings" / "moment"

TRAIN_ZIPS = {
    "Bag":   DATA_DIR / "SHL-2026-Train_Bag.zip",
    "Hips":  DATA_DIR / "SHL-2026-Train_Hips.zip",
    "Torso": DATA_DIR / "SHL-2026-Train_Torso.zip",
}
VAL_ZIP  = DATA_DIR / "SHL-2026-Validation.zip"
TEST_ZIP = DATA_DIR / "SHL-2026-Test.zip"

N_FRAMES = {"train": 196072, "val": 28789, "test": 92726}

POSITIONS  = ["Bag", "Hips", "Torso"]
CHANNELS   = ["Acc_x", "Acc_y", "Acc_z",
               "Gyr_x", "Gyr_y", "Gyr_z",
               "Mag_x", "Mag_y", "Mag_z"]

SEQ_RAW    = 500     # raw window length (100 Hz × 5 s)
SEQ_MOMENT = 512     # MOMENT context length (zero-padded)
D_MODEL    = 768     # MOMENT hidden dimension
N_CH       = 9       # sensor channels
BATCH      = 64      # extraction batch size (reduce if OOM)
CHUNK_SIZE = 2048    # rows read from ZIP per iteration

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MOMENT-1-base  (frozen)
# ─────────────────────────────────────────────────────────────────────────────

def load_moment():
    from momentfm import MOMENTPipeline
    print("  Loading MOMENT-1-base (frozen) ...", flush=True)
    model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-base",
        model_kwargs={"task_name": "classification",
                      "n_channels": N_CH, "num_class": 8}
    )
    model.init()
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model ready (frozen).  Parameters: {n_params:,}", flush=True)
    return model.to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDING EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract(model, raw):
    """
    raw : np.ndarray  [N, 9, 500]  float32
    returns            [N, 9, 768]  float16
    """
    from momentfm.utils.masking import Masking

    n   = raw.shape[0]
    out = np.empty((n, N_CH, D_MODEL), dtype=np.float16)

    # Pre-build full attention mask (reused across batches)
    mask_full = torch.zeros((BATCH, SEQ_MOMENT), device=DEVICE)
    mask_full[:, :SEQ_RAW] = 1.0

    for i in range(0, n, BATCH):
        xb = raw[i : i + BATCH]          # [b, 9, 500]
        b  = xb.shape[0]

        padded = np.zeros((b, N_CH, SEQ_MOMENT), dtype=np.float32)
        padded[:, :, :SEQ_RAW] = xb
        x = torch.from_numpy(padded).to(DEVICE)
        m = mask_full[:b]

        xe      = model.normalizer(x=x, mask=m, mode="norm")
        xe      = torch.nan_to_num(xe)
        xe      = model.tokenizer(x=xe)
        enc_in  = model.patch_embedding(xe, mask=m)
        n_pat   = enc_in.shape[2]
        enc_in  = enc_in.reshape(b * N_CH, n_pat, D_MODEL)
        pvm     = Masking.convert_seq_to_patch_view(m, model.patch_len)
        attn    = pvm.repeat_interleave(N_CH, dim=0)
        enc_out = model.encoder(inputs_embeds=enc_in,
                                attention_mask=attn).last_hidden_state
        # Mean-pool patches → [b, 9, 768]
        enc_out = enc_out.reshape(b, N_CH, n_pat, D_MODEL).mean(dim=2)
        out[i : i + b] = enc_out.cpu().float().numpy().astype(np.float16)

    return out   # [N, 9, 768]


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING FROM ZIP  (same structure as LBX / PRIMUS)
# ─────────────────────────────────────────────────────────────────────────────

def _inner_path(prefix, position, filename):
    """Build path inside ZIP: prefix/position/filename.txt (or prefix/filename.txt for test)."""
    if position:
        return f"{prefix}/{position}/{filename}.txt"
    return f"{prefix}/{filename}.txt"


def iter_chunks(zip_path, prefix, position, n_rows, has_label):
    """
    Yield (raw_chunk [cs, 9, 500], labels_chunk [cs,] or None) from ZIP.
    raw_chunk has channels-first layout matching MOMENT's expected input.
    """
    with zipfile.ZipFile(zip_path, "r") as z:
        handles = {ch: z.open(_inner_path(prefix, position, ch))
                   for ch in CHANNELS}
        lh = z.open(_inner_path(prefix, position, "Label")) if has_label else None

        row = 0
        while row < n_rows:
            cs  = min(CHUNK_SIZE, n_rows - row)
            # [cs, 9, 500]  channels-first for MOMENT
            raw = np.zeros((cs, N_CH, SEQ_RAW), dtype=np.float32)
            for j, ch in enumerate(CHANNELS):
                for i in range(cs):
                    line = handles[ch].readline().decode().strip().replace(",", " ")
                    raw[i, j, :] = np.array(line.split(), dtype=np.float32)[:SEQ_RAW]
            labels = None
            if has_label:
                labels = np.zeros(cs, dtype=np.int64)
                for i in range(cs):
                    line = lh.readline().decode().strip()
                    labels[i] = int(line.replace(",", " ").split()[0])
            yield raw, labels
            row += cs

        for h in handles.values():
            h.close()
        if lh:
            lh.close()


# ─────────────────────────────────────────────────────────────────────────────
# PROCESS ONE POSITION
# ─────────────────────────────────────────────────────────────────────────────

def process_position(model, zip_path, prefix, position, n_rows,
                     out_dir, has_label, tag=None):
    if tag is None:
        tag = position if position else "test"

    emb_path = out_dir / f"{tag}_emb.npy"
    lbl_path = out_dir / "labels.npy"

    # Cache check
    if not has_label and emb_path.exists():
        arr = np.load(emb_path, mmap_mode="r")
        print(f"  [{tag}] cached {arr.shape} — skipping.", flush=True)
        return None
    if has_label and emb_path.exists() and lbl_path.exists():
        arr = np.load(emb_path, mmap_mode="r")
        print(f"  [{position}] cached {arr.shape} — skipping.", flush=True)
        return np.load(lbl_path)

    emb_all = np.zeros((n_rows, N_CH, D_MODEL), dtype=np.float16)
    lbl_all = np.zeros(n_rows, dtype=np.int64) if has_label else None

    row  = 0
    pbar = tqdm(total=n_rows, desc=f"  {tag}", unit="frames")
    t0   = time.time()

    for raw_chunk, lbl_chunk in iter_chunks(zip_path, prefix, position,
                                             n_rows, has_label):
        cs = len(raw_chunk)
        emb_chunk = extract(model, raw_chunk)        # [cs, 9, 768] float16
        emb_all[row : row + cs] = emb_chunk
        if has_label:
            lbl_all[row : row + cs] = lbl_chunk
        row += cs
        pbar.update(cs)

    pbar.close()
    dt  = time.time() - t0
    fps = n_rows / dt

    np.save(emb_path, emb_all)
    size_mb = emb_path.stat().st_size / 1e6
    print(f"    Saved {tag}_emb.npy  {emb_all.shape}  "
          f"({size_mb:.1f} MB)  [{dt:.1f} s  /  {fps:.0f} frames/s]", flush=True)

    if has_label and not lbl_path.exists():
        np.save(lbl_path, lbl_all)
        print(f"    Saved labels.npy  {lbl_all.shape}", flush=True)

    del emb_all
    gc.collect()
    return lbl_all


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  MOMENT Phase 1 (Final): Embedding Extraction")
    print("=" * 62)
    print(f"  Device : {DEVICE}")
    print(f"  Data   : {DATA_DIR}")
    print(f"  Output : {OUTPUT_DIR}")
    print(f"  Batch  : {BATCH} frames\n")

    model = load_moment()
    print()

    preprocess_start = time.time()

    # ── TRAIN ─────────────────────────────────────────────────────────────────
    print("[1/3] TRAIN")
    train_out = OUTPUT_DIR / "train"
    train_out.mkdir(parents=True, exist_ok=True)
    labels_saved = False
    for pos, zpath in TRAIN_ZIPS.items():
        lbl = process_position(model, zpath, "train", pos,
                               N_FRAMES["train"], train_out, has_label=True)
        if lbl is not None and not labels_saved:
            lbl_path = train_out / "labels.npy"
            if not lbl_path.exists():
                np.save(lbl_path, lbl)
                print(f"    Saved labels.npy  {lbl.shape}", flush=True)
            labels_saved = True

    # ── VALIDATION ────────────────────────────────────────────────────────────
    print("\n[2/3] VALIDATION")
    val_out = OUTPUT_DIR / "val"
    val_out.mkdir(parents=True, exist_ok=True)
    labels_saved = False
    for pos in POSITIONS:
        lbl = process_position(model, VAL_ZIP, "validation", pos,
                               N_FRAMES["val"], val_out, has_label=True)
        if lbl is not None and not labels_saved:
            lbl_path = val_out / "labels.npy"
            if not lbl_path.exists():
                np.save(lbl_path, lbl)
                print(f"    Saved labels.npy  {lbl.shape}", flush=True)
            labels_saved = True

    # ── TEST ──────────────────────────────────────────────────────────────────
    print("\n[3/3] TEST")
    test_out = OUTPUT_DIR / "test"
    test_out.mkdir(parents=True, exist_ok=True)
    process_position(model, TEST_ZIP, "test", "", N_FRAMES["test"],
                     test_out, has_label=False, tag="test")

    total_time = time.time() - preprocess_start

    # ── SUMMARY ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  Phase 1 complete!")
    print(f"  Total preprocessing time: {total_time / 60:.1f} min  ({total_time:.1f} s)")
    print(f"  Output: {OUTPUT_DIR}")
    for split_name in ["train", "val", "test"]:
        d = OUTPUT_DIR / split_name
        if d.is_dir():
            for f in sorted(d.iterdir()):
                arr  = np.load(f, mmap_mode="r")
                size = f.stat().st_size / 1e6
                print(f"    {split_name}/{f.name:35s}  {str(arr.shape):20s}  {size:.1f} MB")
    print("=" * 62)


if __name__ == "__main__":
    main()
