# ML Assignment 3 — CIFAR-10: MLPs, CNNs, autoencoders, SVMs and clustering

Mohammed Aflah · Roll number **P26AI0009**

All code, the saved split, the final logs and the figures are in this repository; every number
in the report (`report.tex`, CVPR two-column PDF) comes from running these scripts.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Main runs: Google Colab (T4 GPU); the AE-512 retrain (`q4_prep_ae.py`) ran locally on Apple
Silicon (MPS). The code picks CUDA, MPS or CPU automatically. Hardware can change the last
digits of every number; the seed fixes everything else. B
## Configuration

There is no separate config file — the hyperparameters sit at the top of the script that uses
them. **The roll number sets the seed:** the numeric characters of `P26AI0009`, kept in order,
form the integer seed **260009** used for the stratified 45,000/5,000 train/validation split
(`split.npz`). The same seed drives every model initialisation, the Q1(b) label-noise draw, the
fixed Q2 pixel permutation, the fixed noisy copies of the validation/test sets in Q3(b), and the
Q4 SVM subset (1,000 images per class, drawn once before any Q4 model selection and saved to
`q4_subset.npz`). The split is created automatically on first use; every script then loads it
from `split.npz`.

## Reproduce everything

```bash
chmod +x run_all.sh   # once
./run_all.sh          # every experiment in order; each step reuses the outputs of the previous ones
```

or one step at a time (run from the repository root):

| Step | Command | Produces |
|---|---|---|
| split | automatic on first use | `split.npz` |
| Q1(a) | `.venv/bin/python q1a.py` | `q1a_summary.csv`, `q1a_curves.png`, checkpoints |
| Q1(b) | `.venv/bin/python q1b.py` | memorisation trajectories, `q1b_memorisation.png`, per-epoch CSV |
| Q2(a) | `.venv/bin/python q2_a.py` | clean comparison + 3-seed test runs |
| Q2(b) | `.venv/bin/python q2_b.py` | shuffled-pixel condition |
| Q2(c) | `.venv/bin/python q2_c.py` | gray/blur conditions, `q2c_analysis.png` |
| Q3(a) | `.venv/bin/python q3_a.py` | `q3_a_results.json`, `ckpt/q3_ae{32,128,512}.pt` |
| Q3(b) | `.venv/bin/python q3_b.py` | DAE + frozen-CNN evaluation, `q3b_examples.png` |
| Q3(c) | `.venv/bin/python q3_c.py` | linear/kNN probes on frozen codes |
| Q4 prep | `.venv/bin/python q4_prep_ae.py` | only if `ckpt/q3_ae512.pt` is missing; writes `q4_ae512_retrain.json` |
| Q4(a) | `.venv/bin/python q4_a.py` | `ckpt/q4_codes.npz`, `q4_subset.npz` (first use) |
| Q4(b) | `.venv/bin/python q4_b.py` | Q4(b) results |
| Q4(c) | `.venv/bin/python q4_c.py` | Q4(c) results |
| report | `tectonic report.tex` | `report.pdf` |

> **Note on `ckpt/q3_ae512.pt`.** The original Q3(a) AE-512 checkpoint was lost before it was
> backed up from google collab (GPU limit reached). The copy in `ckpt/` was regenerated with `q4_prep_ae.py` using the same
> architecture, seed, optimiser and 30-epoch schedule; its MSE is in `q4_ae512_retrain.json`
> (original run: 0.0263 val / 0.0262 test). All Q3(a) table numbers in the report come from the
> original Colab run.

## Layout

- `cifar_utils.py` — data loading, stratified split (`split.npz`), seeding
- `ae_utils.py` — ConvAE definition, AE training and encoding helpers
- `q1a.py`, `q1b.py` — Q1: parameter-matched MLP vs CNN; memorisation under label noise
- `q2_a.py`, `q2_b.py`, `q2_c.py` — Q2 conditions; `q2_predictions.md` holds the predictions and
  decision rule, committed before the Q2 runs
- `q3_a.py`, `q3_b.py`, `q3_c.py` — Q3: autoencoders, denoising, linear/kNN probes
- `q4_utils.py`, `q4_prep_ae.py`, `q4_a.py`–`q4_c.py` 
  AE codes
- `ckpt/` — model checkpoints
- `*.json`, `*.csv` — metrics and final logs; `*.png` — figures used in the report


