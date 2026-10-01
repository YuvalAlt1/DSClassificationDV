"""Run the trained alcohol-text classifier over a directory of images."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib

from alcohol_classifier import EasyOCRExtractor, combine_ocr_text, predict_with_model_bundle


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(input_dir: Path):
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def run(input_dir: Path, output_csv: Path, model_path: Path, cache_dir: Path | None) -> int:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if not model_path.is_file():
        raise ValueError(
            f"Model bundle does not exist: {model_path}. Run train_text_model.py first."
        )

    images = iter_images(input_dir)
    model_bundle = joblib.load(model_path)
    extractor = EasyOCRExtractor(cache_dir=cache_dir)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "prediction"])
        writer.writeheader()
        for index, image_path in enumerate(images, start=1):
            ocr_text = combine_ocr_text(extractor.extract_variant(image_path, "original"))
            prediction, matches, probability = predict_with_model_bundle(ocr_text, model_bundle)
            writer.writerow({"file_name": image_path.name, "prediction": prediction})
            evidence = ", ".join(matches) if matches else "model"
            print(f"[{index}/{len(images)}] {image_path.name}: {prediction} ({evidence}, {probability:.3f})")

    return len(images)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify alcohol references in image text.")
    parser.add_argument("input_dir", type=Path, help="Directory containing images.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.csv"),
        help="CSV path to create (default: results.csv).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/model_bundle.joblib"),
        help="Trained model bundle path (default: artifacts/model_bundle.joblib).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("artifacts/ocr_cache"),
        help="OCR cache directory; use an empty value to disable caching.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    image_count = run(arguments.input_dir, arguments.output, arguments.model, arguments.cache_dir)
    print(f"Wrote {image_count} predictions to {arguments.output}")