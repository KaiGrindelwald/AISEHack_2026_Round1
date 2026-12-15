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

## Run

```bash
pip install torch torch_geometric rdkit xgboost catboost scipy scikit-learn pandas
python polymer_pipeline.py --data-dir .            # full run; a GPU is strongly recommended
python polymer_pipeline.py --data-dir . --debug    # ~4 min CPU smoke run on 400 molecules
```

The script writes `submission.csv` and `oof_predictions.csv`, and appends a row to `results.csv` with every leg's
OOF R², the stack weights, the fold spread and the config. On Kaggle it finds the competition folder by itself, and
it also runs unchanged in a notebook cell. `base_line_model.ipynb` is the first single-model baseline.
