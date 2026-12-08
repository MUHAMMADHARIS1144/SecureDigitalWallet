# Model provenance - `sdw_deepfake_cnn_v1`

| Item | Value |
|---|---|
| Architecture | `SDWForensicCNN` (`sdw_cuda/model.py`), two inputs: 128x128 RGB (from `resize_normalize_kernel`) and a 16x16 native-resolution forensic block-variance map (from `highpass_residual_kernel` + `block_residual_var_kernel`) |
| Parameters | about 226 K, GroupNorm (no BatchNorm) |
| Origin | Trained **from scratch, locally**, by `python manage.py train-detector` / `sdw_cuda/train_detector.py` |
| Pretrained weights / external data | **None.** No downloaded checkpoint, dataset or API |
| Training data | Procedural scenes from `corpus/synth.py`, seeds disjoint from the demo corpus; matched genuine/manipulated pairs; both classes receive the same deployment JPEG/PNG storage encode |
| Manipulation families | splice with resampling mismatch; local smoothing/retouch |
| Weights file | `models/sdw_deepfake_cnn_v1.pt` (small, tracked in git) |
| Recorded metrics & seed | `models/sdw_deepfake_cnn_v1.provenance.json` (held-out split metrics, timings, device used for training) |

## Why this model exists
The assignment needs a deepfake detector that runs through the custom CUDA
preprocessing path. A genuinely useful pretrained face-forensics checkpoint
could not be fetched in this offline-allowlisted environment, and shipping
an untrusted binary checkpoint would be worse. A small locally trained
model with transparent provenance is the honest alternative.

## What its score means
`score = 100 x P(manipulated)`. Default decision threshold 50, with
`UNCERTAIN` for scores within +-7.5 of it. This is a model confidence on
synthetic manipulation families, **not** a percentage of altered pixels and not
a statement about real-world deepfakes.

## Changelog
* **1.1** - first working model. 88 % held-out accuracy on its own distribution
  but AUC 0.68 on JPEG corpus files: training images were never JPEG-encoded
  while deployed images always are (train/deploy skew).
* **1.2** - every training example (both classes) is passed through the
  deployment storage encode. Metrics are in the provenance JSON.

## Retrain
```bash
python manage.py train-detector --pairs 1500 --epochs 24   # about 13 min on 4 CPU cores
```
