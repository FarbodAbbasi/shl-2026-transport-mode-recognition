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

DATA_DIR     = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(DATA_DIR, "embeddings", "limubert")
WEIGHTS_PATH = os.path.join(DATA_DIR, "limu_bert_x.pt")
WEIGHTS_URL  = ("https://github.com/WANDS-HKUST/LIMU-BERT_Experience"
                "/raw/main/weights/limu_bert_x.pt")

POSITIONS     = ["Bag", "Hips", "Torso"]
N_SUBWINDOWS  = 5
SUBWIN_LEN    = 100
TARGET_LEN    = 20
MAG_LEN       = 120
HIDDEN_DIM    = 72
HIDDEN_DIM_OUT = HIDDEN_DIM * 2   # mean+std → 144 per sub-window
HC_DIM        = 49
BATCH_SIZE    = 512
CHUNK_SIZE    = 2048

DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps"  if torch.backends.mps.is_available()
          else "cpu")

N_FRAMES = {"train": 196072, "val": 28789, "test": 92726}

SENSORS = ["Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z",
           "Mag_x", "Mag_y", "Mag_z"]

# FFT bins for HC features (100 Hz, 500 samples)
FS       = 100
N_SAMP   = 500
_FREQS   = np.fft.rfftfreq(N_SAMP, d=1.0 / FS)
_M_02    = (_FREQS >= 0.1)  & (_FREQS <  2.0)
_M_25    = (_FREQS >= 2.0)  & (_FREQS <  5.0)
_M_515   = (_FREQS >= 5.0)  & (_FREQS < 15.0)
_M_1530  = (_FREQS >= 15.0) & (_FREQS < 30.0)
_M_3050  = (_FREQS >= 30.0) & (_FREQS <= 50.0)
_LOG_N   = math.log(len(_FREQS))
_LAG_25  = 25
_LAG_50  = 50

# ─────────────────────────────────────────────────────────────────────────────
# LIMU-BERT-X MODEL
# ─────────────────────────────────────────────────────────────────────────────

def _gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def _split_last(x, shape):
    shape = list(shape)
    if -1 in shape:
        shape[shape.index(-1)] = int(x.size(-1) / -np.prod(shape))
    return x.view(*x.size()[:-1], *shape)

def _merge_last(x, n_dims):
    s = x.size()
    return x.view(*s[:-n_dims], -1)


class _LayerNorm(nn.Module):
    def __init__(self, hidden, eps=1e-12):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(hidden))
        self.beta  = nn.Parameter(torch.zeros(hidden))
        self.eps   = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        return self.gamma * (x - u) / torch.sqrt(s + self.eps) + self.beta


class _Embeddings(nn.Module):
    def __init__(self, feature_num, hidden, seq_len):
        super().__init__()
        self.lin       = nn.Linear(feature_num, hidden)
        self.pos_embed = nn.Embedding(seq_len, hidden)
        self.norm      = _LayerNorm(hidden)

    def forward(self, x):
        pos = torch.arange(x.size(1), dtype=torch.long, device=x.device)
        pos = pos.unsqueeze(0).expand(x.size(0), -1)
        return self.norm(self.lin(x) + self.pos_embed(pos))


class _Attention(nn.Module):
    def __init__(self, hidden, n_heads):
        super().__init__()
        self.proj_q = nn.Linear(hidden, hidden)
        self.proj_k = nn.Linear(hidden, hidden)
        self.proj_v = nn.Linear(hidden, hidden)
        self.n_heads = n_heads

    def forward(self, x):
        q = _split_last(self.proj_q(x), (self.n_heads, -1)).transpose(1, 2)
        k = _split_last(self.proj_k(x), (self.n_heads, -1)).transpose(1, 2)
        v = _split_last(self.proj_v(x), (self.n_heads, -1)).transpose(1, 2)
        scores = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(k.size(-1)), dim=-1)
        return _merge_last((scores @ v).transpose(1, 2).contiguous(), 2)


class _FFN(nn.Module):
    def __init__(self, hidden, hidden_ff):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden_ff)
        self.fc2 = nn.Linear(hidden_ff, hidden)

    def forward(self, x):
        return self.fc2(_gelu(self.fc1(x)))


class _Transformer(nn.Module):
    def __init__(self, feature_num, hidden, hidden_ff, n_layers, n_heads, seq_len):
        super().__init__()
        self.embed    = _Embeddings(feature_num, hidden, seq_len)
        self.n_layers = n_layers
        self.attn     = _Attention(hidden, n_heads)
        self.proj     = nn.Linear(hidden, hidden)
        self.norm1    = _LayerNorm(hidden)
        self.pwff     = _FFN(hidden, hidden_ff)
        self.norm2    = _LayerNorm(hidden)

    def forward(self, x):
        h = self.embed(x)
        for _ in range(self.n_layers):
            h = self.norm1(h + self.proj(self.attn(h)))
            h = self.norm2(h + self.pwff(h))
        return h


class LIMUBertX(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = _Transformer(
            feature_num=6, hidden=72, hidden_ff=144,
            n_layers=4, n_heads=4, seq_len=20)

    def forward(self, x):
        return self.transformer(x)


# ─────────────────────────────────────────────────────────────────────────────
# WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

def _download_weights():
    if os.path.exists(WEIGHTS_PATH):
        print(f"  Weights found: {WEIGHTS_PATH}")
        return
    print(f"  Downloading LIMU-BERT-X weights...")

    def _progress(count, block, total):
        print(f"\r  {min(count*block/total*100, 100):.1f}%", end="", flush=True)

    urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH, _progress)
    print(f"\n  Saved to {WEIGHTS_PATH}")


def load_model():
    _download_weights()
    model = LIMUBertX()
    raw   = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
    own   = model.state_dict()
    matched = {k: v for k, v in raw.items()
               if k in own and own[k].shape == v.shape}
    own.update(matched)
    model.load_state_dict(own)
    print(f"  Loaded {len(matched)}/{len(own)} weight tensors")
    for p in model.parameters():
        p.requires_grad = False
    return model.to(DEVICE).eval()


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _inner_path(prefix, position, filename):
    if position:
        return f"{prefix}/{position}/{filename}.txt"
    return f"{prefix}/{filename}.txt"


def iter_chunks(zip_path, prefix, position, n_rows, has_label):
    with zipfile.ZipFile(zip_path, "r") as z:
        handles = {s: z.open(_inner_path(prefix, position, s)) for s in SENSORS}
        lh = z.open(_inner_path(prefix, position, "Label")) if has_label else None
        row = 0
        while row < n_rows:
            cs  = min(CHUNK_SIZE, n_rows - row)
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
# PREPROCESSING — BERT + MAG
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_bert_mag(imu):
    """imu (N,500,9) → bert_in (N,5,20,6), mag_out (N,120,3)"""
    N       = len(imu)
    acc_gyr = imu[:, :, :6]
    mag     = imu[:, :, 6:]

    bert_in = np.zeros((N, N_SUBWINDOWS, TARGET_LEN, 6), dtype=np.float32)
    for sw in range(N_SUBWINDOWS):
        s, e    = sw * SUBWIN_LEN, (sw + 1) * SUBWIN_LEN
        chunk   = acc_gyr[:, s:e, :]
        flat    = chunk.transpose(0, 2, 1).reshape(N * 6, SUBWIN_LEN)
        flat_r  = resample(flat, TARGET_LEN, axis=1).astype(np.float32)
        sw_data = flat_r.reshape(N, 6, TARGET_LEN).transpose(0, 2, 1)
        mu      = sw_data.mean(axis=1, keepdims=True)
        sig     = sw_data.std(axis=1,  keepdims=True) + 1e-8
        bert_in[:, sw] = (sw_data - mu) / sig

    flat_mag = mag.transpose(0, 2, 1).reshape(N * 3, 500)
    flat_mag_r = resample(flat_mag, MAG_LEN, axis=1).astype(np.float32)
    mag_out  = flat_mag_r.reshape(N, 3, MAG_LEN).transpose(0, 2, 1)

    return bert_in, mag_out


def extract_embeddings(model, bert_in):
    """bert_in (N,5,20,6) → (N,720)"""
    N   = len(bert_in)
    out = np.zeros((N, N_SUBWINDOWS * HIDDEN_DIM_OUT), dtype=np.float32)
    for s in range(0, N, BATCH_SIZE):
        e    = min(s + BATCH_SIZE, N)
        b    = bert_in[s:e]
        B    = b.shape[0]
        flat = b.reshape(B * N_SUBWINDOWS, TARGET_LEN, 6)
        with torch.no_grad():
            t    = torch.from_numpy(flat).to(DEVICE)
            h    = model(t)
            mean = h.mean(dim=1)
            std  = h.std(dim=1)
            emb  = torch.cat([mean, std], dim=1).reshape(B, N_SUBWINDOWS * HIDDEN_DIM_OUT)
        out[s:e] = emb.cpu().numpy()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# HC FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def _fft_features(smv):
    """7 FFT features. smv: (N,T) → (N,7)"""
    fft_mag = np.abs(np.fft.rfft(smv, axis=1))
    fft_mag[:, 0] = 0.0
    total    = fft_mag.sum(axis=1, keepdims=True) + 1e-8
    dom_freq = _FREQS[fft_mag.argmax(axis=1)]
    e_02     = fft_mag[:, _M_02  ].sum(axis=1) / total[:, 0]
    e_25     = fft_mag[:, _M_25  ].sum(axis=1) / total[:, 0]
    e_515    = fft_mag[:, _M_515 ].sum(axis=1) / total[:, 0]
    e_1530   = fft_mag[:, _M_1530].sum(axis=1) / total[:, 0]
    e_3050   = fft_mag[:, _M_3050].sum(axis=1) / total[:, 0]
    p        = np.clip(fft_mag / total, 1e-12, 1.0)
    ent      = -(p * np.log(p)).sum(axis=1) / _LOG_N
    return np.stack([dom_freq, e_02, e_25, e_515, e_1530, e_3050, ent], axis=1)


def _fft_band_energies(smv):
    """5 FFT band energies. smv: (N,T) → (N,5)"""
    fft_mag = np.abs(np.fft.rfft(smv, axis=1))
    fft_mag[:, 0] = 0.0
    total  = fft_mag.sum(axis=1, keepdims=True) + 1e-8
    return np.stack([
        fft_mag[:, _M_02  ].sum(axis=1) / total[:, 0],
        fft_mag[:, _M_25  ].sum(axis=1) / total[:, 0],
        fft_mag[:, _M_515 ].sum(axis=1) / total[:, 0],
        fft_mag[:, _M_1530].sum(axis=1) / total[:, 0],
        fft_mag[:, _M_3050].sum(axis=1) / total[:, 0],
    ], axis=1)


def _zcr(smv):
    c  = smv - smv.mean(axis=1, keepdims=True)
    return ((np.sign(c[:, 1:]) * np.sign(c[:, :-1]) < 0)
            .sum(axis=1).astype(np.float32) / (N_SAMP - 1))


def _autocorr(smv, lag):
    c   = smv - smv.mean(axis=1, keepdims=True)
    var = (c ** 2).mean(axis=1) + 1e-8
    return (c[:, :N_SAMP - lag] * c[:, lag:]).mean(axis=1).astype(np.float32) / var


def extract_hc_features(imu):
    """imu (N,500,9) → (N,49)"""
    acc = imu[:, :, 0:3]
    gyr = imu[:, :, 3:6]
    mag = imu[:, :, 6:9]

    acc_smv      = np.sqrt((acc ** 2).sum(axis=2))
    gyr_smv      = np.sqrt((gyr ** 2).sum(axis=2))
    mag_smv      = np.sqrt((mag ** 2).sum(axis=2))

    jerk         = np.diff(acc, axis=1) * FS
    jerk_smv     = np.sqrt((jerk ** 2).sum(axis=2))

    return np.concatenate([
        acc.mean(axis=1), acc.std(axis=1),           # 3+3
        gyr.mean(axis=1), gyr.std(axis=1),           # 3+3
        acc_smv.mean(axis=1, keepdims=True),          # 1
        acc_smv.std( axis=1, keepdims=True),          # 1
        gyr_smv.mean(axis=1, keepdims=True),          # 1
        gyr_smv.std( axis=1, keepdims=True),          # 1
        _fft_features(acc_smv),                       # 7
        _fft_features(gyr_smv),                       # 7
        _zcr(acc_smv)[:, None],                       # 1
        _zcr(gyr_smv)[:, None],                       # 1
        jerk_smv.mean(axis=1, keepdims=True),         # 1
        jerk_smv.std( axis=1, keepdims=True),         # 1
        _autocorr(acc_smv, _LAG_25)[:, None],         # 1
        _autocorr(acc_smv, _LAG_50)[:, None],         # 1
        mag_smv.mean(axis=1, keepdims=True),          # 1
        mag_smv.std( axis=1, keepdims=True),          # 1
        mag.mean(axis=1),                             # 3
        mag.std( axis=1),                             # 3
        _fft_band_energies(mag_smv),                  # 5
    ], axis=1).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# PROCESS ONE POSITION  (single pass — saves bert_emb, mag, hc)
# ─────────────────────────────────────────────────────────────────────────────

def process_position(model, zip_path, prefix, position, n_rows,
                     out_dir, has_label, tag=None):
    if tag is None:
        tag = position if position else "test"

    emb_path = os.path.join(out_dir, f"{tag}_bert_emb.npy")
    mag_path = os.path.join(out_dir, f"{tag}_mag.npy")
    hc_path  = os.path.join(out_dir, f"{tag}_hc.npy")

    # Check if all three exist and HC has right feature count
    hc_ok = False
    if os.path.exists(hc_path):
        existing = np.load(hc_path, mmap_mode='r')
        hc_ok = (existing.shape[1] == HC_DIM)

    if os.path.exists(emb_path) and os.path.exists(mag_path) and hc_ok:
        print(f"  [{tag}] all files exist — skipping.")
        return None

    emb_all = np.zeros((n_rows, N_SUBWINDOWS * HIDDEN_DIM_OUT), dtype=np.float32)
    mag_all = np.zeros((n_rows, MAG_LEN, 3),                    dtype=np.float32)
    hc_all  = np.zeros((n_rows, HC_DIM),                        dtype=np.float32)
    lbl_all = np.zeros(n_rows, dtype=np.int64) if has_label else None

    row  = 0
    pbar = tqdm(total=n_rows, desc=f"  {tag}", unit="frames")

    for imu_chunk, lbl_chunk in iter_chunks(zip_path, prefix, position,
                                             n_rows, has_label):
        cs              = len(imu_chunk)
        bert_in, mag_out = preprocess_bert_mag(imu_chunk)
        emb_chunk       = extract_embeddings(model, bert_in)
        hc_chunk        = extract_hc_features(imu_chunk)

        emb_all[row:row + cs] = emb_chunk
        mag_all[row:row + cs] = mag_out
        hc_all[row:row + cs]  = hc_chunk
        if has_label:
            lbl_all[row:row + cs] = lbl_chunk

        row += cs
        pbar.update(cs)

    pbar.close()

    np.save(emb_path, emb_all)
    np.save(mag_path, mag_all)
    np.save(hc_path,  hc_all)
    print(f"  Saved {tag}_bert_emb.npy {emb_all.shape}")
    print(f"  Saved {tag}_mag.npy      {mag_all.shape}")
    print(f"  Saved {tag}_hc.npy       {hc_all.shape}")

    return lbl_all


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  LIMU-BERT Phase 1 (Final): Embeddings + HC Features")
    print("=" * 62)
    print(f"  Device : {DEVICE}")
    print(f"  Output : {OUTPUT_DIR}")

    print("\nLoading LIMU-BERT-X...")
    model = load_model()
    print("Model ready (frozen).\n")

    preprocess_start = time.time()

    # ── TRAIN ─────────────────────────────────────────────────────────────────
    print("[1/3] TRAIN")
    train_out  = os.path.join(OUTPUT_DIR, "train")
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
    val_out  = os.path.join(OUTPUT_DIR, "val")
    os.makedirs(val_out, exist_ok=True)
    val_zip  = os.path.join(DATA_DIR, "SHL-2026-Validation.zip")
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
    process_position(model, os.path.join(DATA_DIR, "SHL-2026-Test.zip"),
                     "test", "", N_FRAMES["test"], test_out,
                     has_label=False, tag="test")

    total_preprocess_time = time.time() - preprocess_start

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  Phase 1 complete!")
    print(f"  Total preprocessing time: {total_preprocess_time/60:.1f} min  "
          f"({total_preprocess_time:.1f} s)")
    print(f"  Output: {OUTPUT_DIR}")
    for split in ["train", "val", "test"]:
        d = os.path.join(OUTPUT_DIR, split)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                path = os.path.join(d, f)
                arr  = np.load(path)
                size = os.path.getsize(path) / 1e6
                print(f"    {split}/{f:35s}  {str(arr.shape):20s}  {size:.1f} MB")
    print("=" * 62)


if __name__ == "__main__":
    main()
