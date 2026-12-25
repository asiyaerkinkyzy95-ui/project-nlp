# KZMovieSentiment
**Multilingual sentiment classification of Kazakhstan movie reviews**  
Asiya Erkinkyzy · Fatima Zinel | International IT University (IITU) | NLP final project, December 2026

This project evaluates negative, neutral and positive movie reviews in Russian, Kazakh and code-switched text. It combines a class-weighted XLM-RoBERTa trained by the team with the dataset author's fine-tuned RemBERT checkpoint. A word/character TF-IDF + linear SVM provides the lexical baseline.

## Previous E2 results (historical)

| Method | Test macro-F1 |
|---|---:|
| Published SVM | 0.73 |
| Published XLM-RoBERTa | 0.81 |
| Published RemBERT | 0.82 |
| Author's RemBERT, local evaluation | 0.824162 |
| Our validation-selected ensemble | **0.825715** |

Final accuracy **0.946192**; neutral F1 **0.559727**; validation macro-F1 **0.816837**. The final ensemble uses 60% RemBERT and 40% XLM-R with class decision biases. The published result is rounded and the improvement over the locally evaluated checkpoint is only 0.001553; no significance test or global SOTA claim is made.

![Test benchmark](figures/test_benchmark.png)

## Repository
- `notebooks/01_experiments.ipynb` — clean reproduction of the original experiments, including 30k and full 80k training, baseline, validation-based blend selection and primary test; later experiments are validation-only.
- `notebooks/02_recorded_results.ipynb` — original observed metrics, redrawn figures and demo outputs, viewable without GPU. Archived numbers are explicitly labeled.
- `notebooks/03_demo.ipynb` — live inference with the saved original ensemble, no retraining.
- `results/` — aggregate measurements, epoch histories, recipe JSONs, confusion matrix and demo observations.
- `figures/` — graphs derived from recorded metrics.
- `scripts/verify_results.py` — checks macro-F1 and accuracy independently from aggregate confusion counts.
- `report/` — PDF report (LaTeX project supplied separately).

## Run in Colab
1. Accept access conditions for the [dataset](https://huggingface.co/datasets/yeshpanovrustem/100k_movie_reviews_from_kz) and [RemBERT checkpoint](https://huggingface.co/yeshpanovrustem/rembert-sentiment-analysis-polarity-classification).
2. Add a Hugging Face **Read** token to Colab Secrets named `HF_TOKEN`; do not publish it. Use GPU T4 for experiments. The notebook installs the required packages.
3. For new training, open notebook 01. It generates a new run directory and keeps 30k and 80k separate. Model training was not rerun after reorganizing this notebook; stochastic variation may produce slightly different scores.
4. For evidence only, open notebook 02; **do not Run all** to re-create archived outputs. Read the existing output cells or the CSV files.
5. For live prediction, open notebook 03. Set `BASE` to the directory containing `xlm_best/` and `validation_selection.json`. The team's original Google Drive backup is `KZMovieSentiment_final_82571`. Run the load cell, then the example or custom-input cell.
6. For a CPU-only arithmetic check: `python scripts/verify_results.py`.

The ZIP excludes model weights, raw data, API tokens, per-review test labels/predictions and aligned probability arrays. The source dataset and pretrained checkpoint require authorized access. Training can produce new weights; the authors' private backup is required to reproduce the exact original demo. This archive is ready to extract and upload to a GitHub repository; it is not already published.

## Experiment chronology
| Stage | Validation macro-F1 |
|---|---:|
| E1: 30k weighted XLM-R + blend | 0.814466 |
| E2: 80k weighted XLM-R + blend | 0.816837 |
| E3: fine blend (after primary test) | 0.817269 |
| E4: focal-loss XLM-R alone, adjusted | 0.791285 |
| E5: four-model search, previous incumbent retained | 0.817269 |

The 30k history was recovered from earlier Colab screenshot evidence; values shown are transcribed, not new measurements. Other tables are from the student's archived CSV/JSON. The first one-epoch pilot reached raw validation 0.7535 and adjusted 0.7612 (reported rounded); it was superseded by the 3-epoch E1 experiment. Later tests were not used to select a different main winner. Additional validation experiments were exploratory after viewing the primary test, requiring an independent test for confirmation.

## Final E7 Results

- Test Macro-F1: **0.827207**
- Accuracy: **0.945261**
- Validation Macro-F1: **0.826293**
- Neutral F1: **0.5645**

Final ensemble: RemBERT (50%), XLM-RoBERTa (10%),
mDeBERTa (40%).

See [E6/E7 experiments](README_E6_E7.md)
for full results and reproducibility instructions.

## References
- Yeshpanov (2026), [100,000+ Movie Reviews from Kazakhstan](https://aclanthology.org/2026.nlp4dh-1.4/), NLP4DH, doi:10.18653/v1/2026.nlp4dh-1.4.
- Conneau et al. (2020), [XLM-R](https://aclanthology.org/2020.acl-main.747/).
- Chung et al. (2021), [RemBERT](https://openreview.net/forum?id=xpFFI_NtgpW).
- Lin et al. (2017), [Focal Loss](https://arxiv.org/abs/1708.02002).
