# BD Lions — SHL Recognition Challenge 2026

This repository contains the code used by team BD Lions for the SHL Recognition Challenge 2026. The task is transportation mode recognition from smartphone inertial sensor data, using tri-axial accelerometer, gyroscope, and magnetometer signals recorded at three body positions (Bag, Hips, Torso).

Three approaches are implemented, each following the same two-phase pattern: a frozen foundation model produces embeddings from the raw IMU signal, and a small classifier head is trained on top of those embeddings.

| Model | Foundation encoder | Classifier head |
|---|---|---|
| LIMU-BERT-X | LIMU-BERT-X (frozen, auto-downloaded) | MagCNN + hand-crafted features → MLP |
| PRIMUS | PRIMUS (frozen, auto-downloaded from Zenodo) | MagCNN + hand-crafted features → MLP |
| MOMENT baseline | MOMENT-1-base (frozen, via `momentfm`/HuggingFace) | MLP |

## Target classes

All three classifiers predict 8 transportation modes: `Still, Walk, Run, Bike, Bus, Car, Train, Subway`.

## Dataset

The SHL 2026 Challenge dataset is not included in this repository because of its large size. It can be downloaded from the official SHL Challenge 2026 website:

http://www.shl-dataset.org/challenge-2026/

After downloading, place the dataset ZIP files **in the same folder as the scripts (`src/`)**, since each script resolves its data directory relative to its own location. Use these exact filenames:

```
SHL-2026-Train_Bag.zip
SHL-2026-Train_Hips.zip
SHL-2026-Train_Torso.zip
SHL-2026-Validation.zip
SHL-2026-Test.zip
```

The Hand position is not used, since it is absent from the official test set. Only Bag, Hips, and Torso are processed.

## Pipeline

Each model follows the same two-phase pattern:

- **Phase 1** (`*-phase1-final.py`) loads the raw IMU windows from the dataset ZIPs, runs them through the frozen foundation encoder, and caches the resulting embeddings (plus hand-crafted spectral/statistical features where applicable) to `src/embeddings/<model>/`.
- **Phase 2** (`*-phase2-final.py`) loads the cached embeddings, trains a lightweight classifier head (either 5-fold stratified cross-validation or an 80/20 stratified split, configurable via `USE_KFOLD`), evaluates with F1 score, and writes test-set predictions to a `*_predictions.txt` file next to the script.

Foundation model weights are handled automatically:

- **LIMU-BERT-X**: weights auto-downloaded from GitHub on first run.
- **PRIMUS**: checkpoint auto-downloaded from Zenodo (record `15147513`) on first run; if that fails, the script prints a link and expects you to place `primus.ckpt` in `src/` manually.
- **MOMENT-1-base**: loaded automatically via the `momentfm` package (`AutonLab/MOMENT-1-base` on HuggingFace).

Phase 1 scripts require CPU/GPU compute for encoding; Phase 2 scripts print an inference-time and hardware summary after training.

## Run

**LIMU-BERT-X:**
```
python src/limubert-phase1-final.py
python src/limubert-phase2-final.py
```

**PRIMUS:**
```
python src/primus-phase1-final.py
python src/primus-phase2-final.py
```

**MOMENT baseline:**
```
python src/moment-phase1-final.py
python src/moment-phase2-final.py
```

Each pair must be run in order (Phase 1 before Phase 2) since Phase 2 consumes the embeddings Phase 1 produces.

## Models

- **LIMU-BERT-X + MagCNN + hand-crafted features**: 720-d LIMU-BERT-X embedding + 64-d MagCNN magnetometer embedding + 49-d hand-crafted spectral/statistical features, fed into an MLP classifier head.
- **PRIMUS + MagCNN + hand-crafted features**: 512-d PRIMUS embedding + 64-d MagCNN magnetometer embedding + 49-d hand-crafted features, fed into an MLP classifier head.
- **MOMENT-1-base baseline**: 6912-d embedding (9 channels × 768) from MOMENT-1-base, fed directly into an MLP classifier head, with no MagCNN or hand-crafted features.

All foundation encoders are kept frozen; only the lightweight task-specific classifier heads are trained (5-fold stratified CV or an 80/20 stratified split, with class-weighted sampling and early stopping).

## Requirements

```
pip install -r requirements.txt
```

Requires Python 3.9+ and PyTorch. A CUDA or Apple Silicon (MPS) GPU is recommended for Phase 1 embedding extraction; all scripts fall back to CPU automatically.

## Outputs (not tracked in this repository)

Running the pipeline will generate, alongside the scripts in `src/`:

- `embeddings/<model>/` — cached foundation-model embeddings
- `limu_bert_x.pt`, `primus.ckpt` — downloaded foundation-model weights
- `*_predictions.txt` — test-set predictions per model

These are excluded via `.gitignore` and should not be committed.

## Notes

Generated embeddings, checkpoints, predictions, dataset files, and paper/report PDFs are not included in this repository.
