# BD Lions — SHL Recognition Challenge 2026

This repository contains the code used by team BD Lions for the SHL Recognition Challenge 2026. The task is transportation mode recognition from smartphone inertial sensor data using accelerometer, gyroscope, and magnetometer signals.

## Dataset

The SHL 2026 Challenge dataset is not included in this repository because of its large size. It can be downloaded from the official SHL Challenge 2026 website:

http://www.shl-dataset.org/challenge-2026/

After downloading, place the dataset ZIP files in the project root directory with these names:

```
SHL-2026-Train_Bag.zip
SHL-2026-Train_Hips.zip
SHL-2026-Train_Torso.zip
SHL-2026-Validation.zip
SHL-2026-Test.zip
```

Note: the Hand position is not used, since it is absent from the official test set.

## Pipeline

Each model has two phases:

- **Phase 1** extracts frozen foundation-model embeddings and saves them to disk.
- **Phase 2** trains a lightweight classifier and generates test predictions.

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

## Models

- LIMU-BERT-X + MagCNN + hand-crafted features
- PRIMUS + MagCNN + hand-crafted features
- MOMENT-1-base baseline

All foundation encoders are kept frozen; only lightweight task-specific classifier heads are trained.

## Requirements

```
pip install -r requirements.txt
```

## Notes

Generated embeddings, checkpoints, predictions, dataset files, and paper/report PDFs are not included in this repository.
