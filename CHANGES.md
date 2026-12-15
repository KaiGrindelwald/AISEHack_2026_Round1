# Polish pass (Dec 2026)

Verified here: `python polymer_pipeline.py --debug` runs end to end on CPU (both GNN legs, XGBoost, stack,
submission, log) in 4.3 min. I did not run a full-size training (CPU-only sandbox), so leaderboard-scale numbers
are yours to regenerate. Expect the GNN OOF scores to come out a bit lower than in your old `results.csv`. That is the
fix working, not a regression.

## Fixed
- Selection leak in the GNN OOF scores. Each fold's GNN picked its best epoch by R² on the held-out fold, and those
  same held-out predictions became the OOF used for (a) the reported CV score and (b) fitting the stacker. So GNN
  OOF was optimistically biased, and the tree legs (fixed tree count, no selection) were not. As a result the stacker
  systematically over-weighted the GNN legs. Early stopping now uses an inner scaffold split (1/8) of the training
  fold (`CFG.INNER_VAL_FOLDS`), and the held-out fold is touched only for prediction.
- The stack R² was fitted and scored on the same rows. The NNLS weights are now also cross-fitted (fit on the other
  folds, score this one). That number is printed next to the in-sample one and logged as `stack_R2_crossfit`.
  Quote the cross-fitted number.

## Added
- CLI (`--data-dir`, `--debug`, `--cv`). It uses `parse_known_args`, so Kaggle notebooks are unaffected.
- `--debug` now also shrinks tree counts and TTA, so the smoke run takes minutes instead of most of an hour.
- README (the old one was empty): problem, architecture sketch, validation design, how to run.
- `.gitignore` for run outputs.

## Know this before an interview
- Why scaffold CV: random splits put near-duplicate polymers in train and test, which inflates R².
- Why the leak mattered for stacking specifically: the meta-learner trusts whichever leg looks best out-of-fold,
  so a biased OOF directly becomes a biased weight.
- D-MPNN passes messages on directed bonds rather than atoms, which avoids "tottering" (a message flowing straight
  back along the edge it came from).
- FiLM: the descriptor branch outputs a per-channel scale γ and shift β applied to the graph embedding, so global
  physics features modulate the learned representation instead of being concatenated at the end.

## Likely interview questions
1. How would you get calibrated uncertainty from this? (seed/fold ensemble variance; conformal on OOF residuals)
2. Tg has 2× the labels of Egc. Did multi-task help Egc, and how would you check? (compare `gnn_mt` vs `gnn_st` per target)
3. Why NNLS with an intercept instead of a ridge or LightGBM meta-model?
4. How do the `*` attachment points affect featurization, and would you model periodicity explicitly?
