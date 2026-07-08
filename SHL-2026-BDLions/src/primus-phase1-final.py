import os
import math
import time
import zipfile
import urllib.request
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(DATA_DIR, "embeddings", "primus")

# PRIMUS checkpoint — place the downloaded .ckpt file here (or update path)
CKPT_PATH     = os.path.join(DATA_DIR, "primus.ckpt")
ZENODO_RECORD = "15147513"   # https://zenodo.org/records/15147513

POSITIONS  = ["Bag", "Hips", "Torso"]
N_FRAMES   = {"train": 196072, "val": 28789, "test": 92726}

# Sampling & preprocessing
SRC_HZ     = 100          # SHL original sample rate
TGT_HZ     = 50           # PRIMUS training rate
SRC_SAMP   = 500          # samples per SHL frame
TGT_SAMP   = SRC_SAMP * TGT_HZ // SRC_HZ   # 250 — PRIMUS input length
MAG_LEN    = 120          # magnetometer target length (matches LIMU-BERT pipeline)

BATCH_SIZE = 512
CHUNK_SIZE = 2048

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps"  if torch.backends.mps.is_available()
    else "cpu"
)

# ─────────────────────────────────────────────────────────────────────────────
# PRIMUS MODEL (self-contained, no pytorch_lightning required)
# Exact architecture from: Nokia-Bell-Labs/pretrained-imu-encoders (imu_models.py)
# ─────────────────────────────────────────────────────────────────────────────

class Block(nn.Module):
    """1-D CNN block used in the PRIMUS backbone.
    Conv1d (dilation=2, no bias) → MaxPool1d(3)  OR  AdaptiveAvgPool1d(embedding_size).
    """
    def __init__(self, in_channels, out_channels, kernel_size,
                 pool_type="max", embedding_size=32):
        super().__init__()
        if pool_type == "max":
            pool_fn = nn.MaxPool1d(kernel_size=3)
        elif pool_type == "adaptive":
            pool_fn = nn.AdaptiveAvgPool1d(output_size=embedding_size)
        else:
            raise ValueError(f"pool_type '{pool_type}' not supported")

        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                dilation=2,
                bias=False,
            ),
            pool_fn,
        )

    def forward(self, x):
        conv_out = self.net[0](x)
        pool = self.net[1]
        # MPS doesn't support AdaptiveAvgPool when input isn't divisible by output
        # or when upsampling (input_size < output_size). Fall back to CPU for that op.
        if x.device.type == "mps" and isinstance(pool, nn.AdaptiveAvgPool1d):
            return pool(conv_out.cpu()).to(x.device)
        return pool(conv_out)


class PRIMUSEncoder(nn.Module):
    """
    Frozen PRIMUS encoder (MW2StackRNNPoolingMultihead).
    Input : (N, 6, T)  — acc+gyro, channels-first, variable T
    Output: dict with keys 'emb' (N,512), 'mmcl' (N,512), 'ssl' (N,512)
    """
    def __init__(self, input_dim: int = 32, size_embeddings: int = 512):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.GroupNorm(2, 6),
            Block(6,          input_dim, 10),
            Block(input_dim,  input_dim,  5),
            Block(input_dim,  input_dim,  5, pool_type="adaptive", embedding_size=32),
            nn.GroupNorm(4, input_dim),
            nn.GRU(batch_first=True,
                   input_size=input_dim,
                   hidden_size=size_embeddings),
        )
        self.ssl_head  = nn.Linear(size_embeddings, size_embeddings)
        self.mmcl_head = nn.Linear(size_embeddings, size_embeddings)

    def forward(self, x):
        # backbone returns GRU output tuple; [1][0] = last hidden (N, hidden)
        emb = self.backbone(x)[1][0]
        return {
            "emb"  : emb,
            "ssl"  : self.ssl_head(emb),
            "mmcl" : self.mmcl_head(emb),
        }


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _get_zenodo_download_url():
    """Query Zenodo API to find the actual checkpoint file URL."""
    import json
    api_url = f"https://zenodo.org/api/records/{ZENODO_RECORD}"
    req = urllib.request.Request(api_url,
                                 headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
    files = data.get("files", [])
    if not files:
        raise RuntimeError("No files found in Zenodo record.")
    # Pick the first .ckpt / .pt / .pth file; fall back to first file
    for f in files:
        fname = f.get("key", "")
        if any(fname.endswith(ext) for ext in (".ckpt", ".pt", ".pth")):
            return f["links"]["self"], fname
    # Fallback — just take the first file
    f = files[0]
    return f["links"]["self"], f["key"]


def _download_checkpoint():
    if os.path.exists(CKPT_PATH):
        print(f"  Checkpoint found: {CKPT_PATH}")
        return

    print(f"  Checkpoint not found — querying Zenodo record {ZENODO_RECORD}...")
    try:
        url, fname = _get_zenodo_download_url()
    except Exception as e:
        print(f"  Could not query Zenodo API: {e}")
        print(f"  Please download manually from:")
        print(f"    https://zenodo.org/records/{ZENODO_RECORD}")
        print(f"  and place the file at: {CKPT_PATH}")
        raise SystemExit(1)

    print(f"  Found: {fname}")
    print(f"  Downloading to: {CKPT_PATH}")
    print("  (This may take a few minutes — the file may be several hundred MB.)")

    def _progress(count, block_size, total):
        downloaded = min(count * block_size, total)
        pct = downloaded / total * 100
        mb  = downloaded / 1e6
        tot_mb = total / 1e6
        print(f"\r  {pct:5.1f}%  {mb:.0f}/{tot_mb:.0f} MB", end="", flush=True)

    tmp_path = CKPT_PATH + ".tmp"
    try:
        urllib.request.urlretrieve(url, tmp_path, _progress)
        os.rename(tmp_path, CKPT_PATH)
        print(f"\n  Download complete → {CKPT_PATH}")
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"\n  Download failed: {e}")
        print(f"  Please download manually from:")
        print(f"    https://zenodo.org/records/{ZENODO_RECORD}")
        print(f"  and place the file at: {CKPT_PATH}")
        raise SystemExit(1)


def load_model() -> PRIMUSEncoder:
    _download_checkpoint()

    raw = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    # Lightning checkpoint wraps weights under 'state_dict'
    if isinstance(raw, dict) and "state_dict" in raw:
        sd = raw["state_dict"]
    else:
        sd = raw   # plain state dict

    model = PRIMUSEncoder()
    own   = model.state_dict()

    # Try stripping common Lightning prefixes
    def _strip(sd, prefix):
        return {k[len(prefix):]: v for k, v in sd.items()
                if k.startswith(prefix)}

    for prefix in ["", "imu_encoder.", "model.", "model.imu_encoder.", "module."]:
        candidate = _strip(sd, prefix) if prefix else sd
        matched = {k: v for k, v in candidate.items()
                   if k in own and own[k].shape == v.shape}
        if len(matched) >= len(own) * 0.8:
            own.update(matched)
            model.load_state_dict(own, strict=False)
            print(f"  Loaded {len(matched)}/{len(own)} tensors "
                  f"(prefix='{prefix}')")
            break
    else:
        # Print available keys to help debug
        print("  WARNING: could not match checkpoint keys automatically.")
        print("  Checkpoint keys (first 30):")
        for k in list(sd.keys())[:30]:
            print(f"    {k}: {sd[k].shape}")
        print("  Model expects:")
        for k, v in own.items():
            print(f"    {k}: {v.shape}")
        raise RuntimeError("Checkpoint key mismatch — see above for details.")

    for p in model.parameters():
        p.requires_grad = False

    return model.to(DEVICE).eval()


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (chunk-based, reads directly from zip)
# ─────────────────────────────────────────────────────────────────────────────

SENSORS = ["Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z",
           "Mag_x", "Mag_y", "Mag_z"]


def _inner_path(prefix, position, filename):
    if position:
        return f"{prefix}/{position}/{filename}.txt"
    return f"{prefix}/{filename}.txt"


def iter_chunks(zip_path, prefix, position, n_rows, has_label):
    """Yields (imu_chunk: (C, 500, 9) float32, label_chunk: (C,) int64 or None)."""
    with zipfile.ZipFile(zip_path, "r") as z:
        handles = {s: z.open(_inner_path(prefix, position, s)) for s in SENSORS}
        lh = z.open(_inner_path(prefix, position, "Label")) if has_label else None

        row = 0
        while row < n_rows:
            cs = min(CHUNK_SIZE, n_rows - row)
            imu = np.zeros((cs, 500, 9), dtype=np.float32)
            for j, s in enumerate(SENSORS):
                for i in range(cs):
                    line = handles[s].readline().decode().strip().replace(",", " ")
                    imu[i, :, j] = np.array(line.split(), dtype=np.float32)[:500]

            labels = None
            if has_label:
                labels = np.zeros(cs, dtype=np.int64)
                for i in range(cs):
                    line = lh.readline().decode().strip()
                    labels[i] = int(line.strip().replace(",", " ").split()[0])

            yield imu, labels
            row += cs

        for h in handles.values():
            h.close()
        if lh:
            lh.close()


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_chunk(imu):
    """
    imu: (N, 500, 9) — raw SHL frame

    Returns:
      primus_in : (N, 6, TGT_SAMP)  acc+gyro, channels-first, 50 Hz, z-normed
      mag_out   : (N, MAG_LEN, 3)   magnetometer, 120 samples, time-first
    """
    N = len(imu)
    acc_gyr = imu[:, :, :6]   # (N, 500, 6)
    mag     = imu[:, :, 6:]   # (N, 500, 3)

    # ── Acc+Gyro: downsample 500→250, z-normalise, channels-first ──────────────
    # Reshape to (N*6, 500) → resample → (N, 6, 250)
    flat    = acc_gyr.transpose(0, 2, 1).reshape(N * 6, SRC_SAMP)   # (N*6, 500)
    flat_r  = resample(flat, TGT_SAMP, axis=1).astype(np.float32)   # (N*6, 250)
    ag_r    = flat_r.reshape(N, 6, TGT_SAMP)                        # (N, 6, 250)

    # Per-sample, per-channel z-normalisation (PRIMUS pre-training convention)
    mu  = ag_r.mean(axis=2, keepdims=True)      # (N, 6, 1)
    sig = ag_r.std(axis=2,  keepdims=True) + 1e-8
    primus_in = (ag_r - mu) / sig               # (N, 6, 250)

    # ── Magnetometer: downsample 500→120, time-first ────────────────────────────
    flat_mag   = mag.transpose(0, 2, 1).reshape(N * 3, SRC_SAMP)    # (N*3, 500)
    flat_mag_r = resample(flat_mag, MAG_LEN, axis=1).astype(np.float32)
    mag_out    = flat_mag_r.reshape(N, 3, MAG_LEN).transpose(0, 2, 1)  # (N,120,3)

    return primus_in, mag_out


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDING EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

PRIMUS_DIM = 512   # mmcl_head output dimension

def extract_embeddings(model: PRIMUSEncoder, primus_in: np.ndarray) -> np.ndarray:
    """
    primus_in : (N, 6, TGT_SAMP)
    Returns   : (N, 512)  — mmcl_head embeddings
    """
    N   = len(primus_in)
    out = np.zeros((N, PRIMUS_DIM), dtype=np.float32)

    for s in range(0, N, BATCH_SIZE):
        e = min(s + BATCH_SIZE, N)
        batch = torch.from_numpy(primus_in[s:e]).to(DEVICE)
        with torch.no_grad():
            emb = model(batch)["mmcl"]   # (B, 128)
        out[s:e] = emb.cpu().numpy()

    return out


# ─────────────────────────────────────────────────────────────────────────────
# PROCESS ONE POSITION
# ─────────────────────────────────────────────────────────────────────────────

def process_position(model, zip_path, prefix, position, n_rows,
                     out_dir, has_label, tag=None):
    if tag is None:
        tag = position if position else "test"

    emb_path = os.path.join(out_dir, f"{tag}_primus_emb.npy")
    mag_path = os.path.join(out_dir, f"{tag}_mag.npy")

    if os.path.exists(emb_path) and os.path.exists(mag_path):
        print(f"  [{tag}] already exists — skipping.")
        return None

    emb_all = np.zeros((n_rows, PRIMUS_DIM), dtype=np.float32)
    mag_all = np.zeros((n_rows, MAG_LEN, 3), dtype=np.float32)
    lbl_all = np.zeros(n_rows, dtype=np.int64) if has_label else None

    row = 0
    pbar = tqdm(total=n_rows, desc=f"  {tag}", unit="frames")

    for imu_chunk, lbl_chunk in iter_chunks(zip_path, prefix, position,
                                             n_rows, has_label):
        cs = len(imu_chunk)

        primus_in, mag_out = preprocess_chunk(imu_chunk)
        emb_chunk          = extract_embeddings(model, primus_in)

        emb_all[row:row + cs] = emb_chunk
        mag_all[row:row + cs] = mag_out
        if has_label:
            lbl_all[row:row + cs] = lbl_chunk

        row += cs
        pbar.update(cs)

    pbar.close()

    np.save(emb_path, emb_all)
    np.save(mag_path, mag_all)
    print(f"  Saved {tag}_primus_emb.npy {emb_all.shape}")
    print(f"  Saved {tag}_mag.npy        {mag_all.shape}")

    return lbl_all


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  PRIMUS Phase 1: Preprocessing & Embedding Extraction")
    print("=" * 62)
    print(f"  Device    : {DEVICE}")
    print(f"  Output    : {OUTPUT_DIR}")
    print(f"  Input Hz  : {SRC_HZ} → {TGT_HZ}  ({SRC_SAMP} → {TGT_SAMP} samples)")
    print(f"  Embedding : {PRIMUS_DIM}-dim (PRIMUS mmcl_head)")

    print("\nLoading PRIMUS encoder...")
    model = load_model()
    print("Model ready (frozen).\n")

    preprocess_start = time.time()

    # ── TRAIN ─────────────────────────────────────────────────────────────────
    print("[1/3] TRAIN")
    train_out = os.path.join(OUTPUT_DIR, "train")
    os.makedirs(train_out, exist_ok=True)
    train_zips = {
        "Bag":   os.path.join(DATA_DIR, "SHL-2026-Train_Bag.zip"),
        "Hips":  os.path.join(DATA_DIR, "SHL-2026-Train_Hips.zip"),
        "Torso": os.path.join(DATA_DIR, "SHL-2026-Train_Torso.zip"),
    }
    labels_saved = False
    for pos, zpath in train_zips.items():
        lbl = process_position(model, zpath, "train", pos,
                               N_FRAMES["train"], train_out, has_label=True)
        if lbl is not None and not labels_saved:
            lbl_path = os.path.join(train_out, "labels.npy")
            if not os.path.exists(lbl_path):
                np.save(lbl_path, lbl)
                print(f"  Saved labels.npy {lbl.shape}")
            labels_saved = True

    # ── VALIDATION ────────────────────────────────────────────────────────────
    print("\n[2/3] VALIDATION")
    val_out = os.path.join(OUTPUT_DIR, "val")
    os.makedirs(val_out, exist_ok=True)
    val_zip = os.path.join(DATA_DIR, "SHL-2026-Validation.zip")
    labels_saved = False
    for pos in POSITIONS:
        lbl = process_position(model, val_zip, "validation", pos,
                               N_FRAMES["val"], val_out, has_label=True)
        if lbl is not None and not labels_saved:
            lbl_path = os.path.join(val_out, "labels.npy")
            if not os.path.exists(lbl_path):
                np.save(lbl_path, lbl)
                print(f"  Saved labels.npy {lbl.shape}")
            labels_saved = True

    # ── TEST ──────────────────────────────────────────────────────────────────
    print("\n[3/3] TEST")
    test_out = os.path.join(OUTPUT_DIR, "test")
    os.makedirs(test_out, exist_ok=True)
    test_zip = os.path.join(DATA_DIR, "SHL-2026-Test.zip")
    process_position(model, test_zip, "test", "",
                     N_FRAMES["test"], test_out, has_label=False, tag="test")

    total_preprocess_time = time.time() - preprocess_start

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  Phase 1 complete!")
    print(f"  Total preprocessing time: {total_preprocess_time/60:.1f} min  "
          f"({total_preprocess_time:.1f} s)")
    print(f"  Embeddings saved to: {OUTPUT_DIR}")
    print("\n  NOTE: HC features ({pos}_hc.npy) can be reused from:")
    print(f"    {os.path.join(DATA_DIR, 'embeddings')}")
    print("  No re-extraction needed — they are sensor-agnostic.\n")
    print("  File summary:")
    for split in ["train", "val", "test"]:
        d = os.path.join(OUTPUT_DIR, split)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                path = os.path.join(d, f)
                size_mb = os.path.getsize(path) / 1e6
                arr = np.load(path)
                print(f"    {split}/{f:35s}  {str(arr.shape):20s}  {size_mb:.1f} MB")
    print("=" * 62)


if __name__ == "__main__":
    main()
