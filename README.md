# DoubleVerify Alcohol-Text Classifier

This submission classifies images as `alcohol` or `non_alcohol` from their superimposed text. The final model uses EasyOCR and a character n-gram TF-IDF logistic-regression classifier, with strict exact-reference overrides for specific alcohol terms.

## Setup

Use Python 3.9 or later.

```powershell
python -m pip install -r requirements.txt
```

On Windows systems where `python` is unavailable on `PATH`, use `py -3.9` in place of `python`.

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

The methodology, error analysis, and measured results are documented in `REPORT.md`.