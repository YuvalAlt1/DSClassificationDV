# Alcohol-Text Image Classifier

A lightweight, production-oriented computer vision and NLP pipeline that classifies images into `alcohol` or `non_alcohol` based on superimposed text. Combining **EasyOCR**, **character n-gram TF-IDF + Logistic Regression**, and **deterministic exact-reference overrides**, the system achieves high precision and sub-second CPU inference without requiring heavy multimodal vision-language models.

## Architecture & Design Decisions

```text
Input Image ──▶ EasyOCR Text Extraction ──▶ Exact-Reference Rule Check ──┬──(Match)──▶ "alcohol"
                                                      │
                                                (No Match)
                                                      ▼
                                     Char N-Gram TF-IDF + Logistic Regression
                                                      │
                                                      ▼
                                     Validation-Tuned Decision Threshold ──▶ Prediction CSV

* **Why Character N-Grams over Word Tokens?** OCR outputs on product labels and promotional graphics frequently contain stylized fonts, partial truncations, or single-character misreads (e.g., `v0dka`, `cabern3t`). Character n-grams preserve subword morphology and remain resilient to OCR noise.
* **Hybrid Rule + ML Guardrails:** High-precision domain keywords and brand/beverage terms trigger strict exact-reference overrides, eliminating false negatives on unambiguous labels while letting the calibrated linear model resolve ambiguous context.
* **Leakage-Safe Splitting (Perceptual Hashing):** Near-duplicate or cropped variants of the same promotional image are grouped via perceptual hashes prior to train/validation/test splitting so identical visual templates cannot leak across splits.

## Repository Structure

```text
├── train_text_model.py       # Perceptual-hash grouping, OCR caching, threshold tuning & evaluation
├── run_inference.py          # Standalone batch inference script outputting two-column CSV
├── artifacts/                # Saved model_bundle.joblib, grouped_splits.json & text_model_metrics.json
├── tests/                    # Unit tests covering preprocessing, rules, and inference outputs
└── requirements.txt          # Pinned Python dependencies
```

## Evaluation Summary

Evaluated on the held-out perceptual-hash-grouped test split (`n = 220`, `ocr_mode = original`, validation F1 = `0.885`, regularization `C = 0.5`, decision threshold `0.50`):

| Class / Metric | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`alcohol`** | **80.8%** | **89.4%** | **84.9%** | 113 |
| **`non_alcohol`** | **87.4%** | **77.6%** | **82.2%** | 107 |
| **Macro Average** | **84.1%** | **83.5%** | **83.5%** | 220 |
| **Overall Accuracy** | — | — | **83.6%** | 220 |

### Test Set Confusion Matrix (`n = 220`)

| Actual \ Predicted | Predicted `alcohol` | Predicted `non_alcohol` |
| :--- | :---: | :---: |
| **Actual `alcohol` (113)** | **101** (TP) | **12** (FN) |
| **Actual `non_alcohol` (107)** | **24** (FP) | **83** (TN) |


## Setup

Use Python 3.9 or later.

```powershell
python -m pip install -r requirements.txt
```

## Train and Evaluate

The command below creates leakage-safe perceptual-hash groups, reuses cached OCR when available, selects the model threshold on validation data, evaluates the held-out test split, and writes `artifacts/model_bundle.joblib` for inference.

```powershell
python train_text_model.py images-20261001T074158Z-1-001\images --ocr-mode original
```

The experiment writes metrics to `artifacts/text_model_metrics.json`, splits to `artifacts/grouped_splits.json`, and the model bundle to `artifacts/model_bundle.joblib`.

## Standalone Inference

Provide a flat directory of images. The script writes the required two-column CSV without labels or OCR text.

```powershell
python run_inference.py path\to\input_images --output results.csv
```

The output format is:

```csv
file_name,prediction
example.jpg,alcohol
```

## Tests

```powershell
python -m unittest discover -s tests
```

The methodology, error analysis, and measured results are documented in ``.
