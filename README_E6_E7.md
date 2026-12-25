# KZMovieSentiment — E6/E7 experiment update

**Authors:** Asiya Erkinkyzy and Fatima Zinel

This is an additive update to the [existing repository](https://github.com/asiyaerkinkyzy95-ui/project-nlp), not a replacement for E1–E5 or their report. Preserve the earlier files. The final selection uses validation only, with the same PC split (80,009 train / 10,829 validation / 9,664 test reviews).

## New experiments

| Experiment | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| Earlier fixed RemBERT/XLM ensemble | 0.816837 | 0.825715 |
| Earlier exploratory best (E3/E5, not tested) | 0.817269 | — |
| E6 RemBERT weighted continuation | 0.810379 | — |
| E6 controlled grid, E6 weight zero | 0.816883 | — |
| E7 mDeBERTa, epoch 1 | 0.773280 | — |
| E7 mDeBERTa, epoch 2 | 0.805641 | 0.814163 |
| Final E7 three-model ensemble | **0.826293** | **0.827207** |

E6 starts from the dataset author's fine-tuned RemBERT, trains its final 12 encoder layers and classification head (seed 42, one epoch, LR 5e-6, batch 8, accumulation 4, max length 256). E6 was not retained in the final ensemble.

E7 fine-tunes `microsoft/mdeberta-v3-base` with class-weighted cross entropy (seed 42, two epochs, LR 2e-5, batch 8, accumulation 4, maximum length 256, AdamW weight decay 0.01, 10% linear warmup, FP16 autocast). Both use normalized inverse-square-root class weights [0.72035036, 1.82587636, 0.45377328].

The final fixed ensemble combines RemBERT (0.50), weighted XLM-RoBERTa (0.10), and mDeBERTa (0.40). After mixing probabilities, add offsets [0.1559274931, 0.5227464857, 0] to their log probabilities, in negative/neutral/positive order. Weights and offsets were selected on validation only.

## Final E7 test

| Model | Macro-F1 | Accuracy |
|---|---:|---:|
| RemBERT (local evaluation) | 0.824162 | 0.946813 |
| XLM-RoBERTa weighted | 0.801972 | 0.934603 |
| mDeBERTa weighted | 0.814163 | 0.939363 |
| Final E7 ensemble | **0.827207** | 0.945261 |

Macro-precision 0.816975, macro-recall 0.839410, Cohen's kappa 0.882065. The neutral class F1 is 0.5645. The ensemble improves macro-F1 numerically, not accuracy.

A paired movie-level bootstrap (495 movies, 5,000 replicates) gives a 95% percentile interval of [−0.0066, 0.0126] for the macro-F1 difference between the final ensemble and RemBERT (+0.0030). The interval includes zero, so statistically significant superiority is not established. Prior use of the same test split means this is not a fresh independent evaluation. The paper's RemBERT test result of 0.82 is rounded; use the local RemBERT result for paired inference. Language comparisons are against local RemBERT; the difference between local language scores and the article remains unexplained, and Kazakh/code-switched test sizes are small.

## Reproducibility

`notebooks/E6_RemBERT_Weighted.ipynb` and `notebooks/E7_mDeBERTa_Ensemble.ipynb` retain the recorded numerical outputs. Cleanup removed incidental troubleshooting, file transfer, private repository identifiers, and transient widget displays. The E6 authentication cell and E7 checkpoint reload have been made explicit. Neither training run was repeated after cleanup. Rerunning training requires authorized HF access, a GPU, and the previous experiment's artifacts (RemBERT_validation_probs.npy, XLM_weighted_validation_probs.npy, validation_selection.json, and the earlier XLM checkpoint). These earlier artifacts and model weights are not duplicated here. The historical E6 environment was not fully version-logged.

Without any model checkpoint or GPU, recompute the final test and bootstrap from included predictions:

```bash
pip install numpy pandas scikit-learn
python scripts/reproduce_e7.py
```

This validates the frozen ensemble, aligns test predictions with the recorded CSV, and checks the reported metrics and bootstrap, using anonymized movie-group identifiers that preserve the original sorted group order. No raw review text or model checkpoints are included. Follow the dataset access terms and verify that publishing per-review derived predictions is permitted; if not, retain the row-level files privately and publish the aggregate JSON/CSV and figures.

Dataset: [100k Movie Reviews from KZ](https://huggingface.co/datasets/yeshpanovrustem/100k_movie_reviews_from_kz). Paper: [Yeshpanov (2026)](https://arxiv.org/abs/2605.08600).

## Files

- `notebooks/`: E6 and E7 cleaned execution notebooks (including bootstrap)
- `results/E6/`: recorded E6 parameters and validation search results
- `results/E7/`: E7 aggregate metrics, original probability arrays, selection and bootstrap; anonymized grouped test predictions
- `figures/E7/`: updated benchmark, language comparison and confusion matrix
- `scripts/reproduce_e7.py`: CPU-only result verification
