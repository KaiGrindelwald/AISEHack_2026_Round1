# Polymer property prediction (AISEHack 2026, Theme 2)

Predicts glass-transition temperature (Tg, °C) and bandgap (Egc, eV) from polymer repeat-unit SMILES
(`*` marks the attachment points). Scored on mean R² across the two targets. Trained from scratch: no external
data and no pretrained weights, per the competition rules.

## Approach

```
SMILES ──► D-MPNN (bond-centred message passing, depth 5) ──┐
     └──► RDKit descriptors ──► MLP ──► FiLM (γ, β) ────────┴─► heads (multi-task or single-task) ──► GNN legs
     └──► descriptors + Morgan bits/counts + MACCS + Avalon ──► XGBoost / CatBoost (per target) ──► tree legs
all legs' out-of-fold predictions ──► per-target non-negative least squares + intercept ──► submission
```

- Data: 6,171 labelled rows (4,143 Tg, 2,028 Egc) pivoted to one row per polymer with NaN for the missing target;
  the multi-task loss masks NaNs. Duplicate measurements are averaged.
- Validation: 5-fold Murcko-scaffold CV, so held-out folds contain unseen ring systems (pessimistic compared with
  a random split; switch with `--cv random` if the test split is random).
- GNN: 3 seeds per fold; early stopping on an inner scaffold split of the training fold; Huber loss on
  standardised targets; randomized-SMILES test-time augmentation.
- Stacking: NNLS keeps weights non-negative, so one leg can't cancel another through extrapolation. The reported
  stack score is cross-fitted (weights fitted on the other folds).

## Results

Scaffold 5-fold CV on the full training set (one Kaggle GPU run, 107 min). R² is computed out-of-fold, and every number is from the corrected pipeline (early stopping nested inside each training fold).

| Model | Tg R² | Band gap R² | Mean |
| --- | --- | --- | --- |
| D-MPNN + FiLM, multi-task | 0.872 | 0.873 | 0.872 |
| D-MPNN + FiLM, single-task | 0.871 | 0.873 | 0.872 |
| XGBoost (descriptors + fingerprints) | 0.873 | 0.886 | 0.880 |
| CatBoost | 0.865 | 0.876 | 0.871 |
| NNLS stack, cross-fitted | 0.884 | 0.893 | 0.888 |

Public leaderboard: 0.904 mean R² (the competition's held-out test set). Fold-level stack R² ranges from 0.836 to 0.913, so the spread between scaffold splits is larger than the gap between models. Errors: RMSE 37 °C for Tg and 0.50 eV for band gap.

![Out-of-fold parity plots](docs/parity.png)

The worst 5% of polymers account for 49% of the squared error on Tg and 44% on band gap. The stack is accurate on typical chemistry; the remaining error sits in a small set of outliers.

What the leakage fix changed: with early stopping chosen on the held-out fold, the two GNN legs scored 0.885 and 0.887 out-of-fold; nested, they score 0.872 each. The tree legs, which have no selection step, did not move. The stacker had been trusting the inflated GNN scores. Their share of the weight drops from 0.60 to 0.50 on Tg and from 0.59 to 0.42 on band gap, with XGBoost taking up the difference. The stack's own score falls from 0.896 to 0.891 in-sample, or 0.888 cross-fitted.

## Run

```bash
pip install torch torch_geometric rdkit xgboost catboost scipy scikit-learn pandas
python polymer_pipeline.py --data-dir .            # full run; a GPU is strongly recommended
python polymer_pipeline.py --data-dir . --debug    # ~4 min CPU smoke run on 400 molecules
```

The script writes `submission.csv` and `oof_predictions.csv`, and appends a row to `results.csv` with every leg's
OOF R², the stack weights, the fold spread and the config. On Kaggle it finds the competition folder by itself, and
it also runs unchanged in a notebook cell. `base_line_model.ipynb` is the first single-model baseline.
