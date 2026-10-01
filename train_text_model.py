"""Train and evaluate a leakage-safe OCR text classifier for alcohol references."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from alcohol_classifier import (
    EasyOCRExtractor,
    combine_ocr_text,
    find_strong_exact_references,
    model_text,
)
from run_inference import iter_images


LABEL_DIRECTORIES = {"alcohol": "alcohol", "non_alcohol": "non_alcohol"}
OCR_MODES = {
    "original": ("original",),
    "adaptive": ("original", "mirrored_enhanced"),
    "full": ("original", "mirrored", "enhanced", "mirrored_enhanced"),
}
HASH_SIZE = 16
NEAR_DUPLICATE_DISTANCE = 6
RANDOM_STATE = 42


@dataclass(frozen=True)
class LabeledImage:
    relative_path: str
    label: str
    group: str


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while item != self.parent[item]:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, first: int, second: int) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root != second_root:
            self.parent[second_root] = first_root


def average_perceptual_hash(image_path: Path) -> int:
    """Return a compact grayscale average hash for duplicate grouping."""
    with Image.open(image_path) as image:
        pixels = np.asarray(
            image.convert("L").resize((HASH_SIZE, HASH_SIZE), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    bits = (pixels >= pixels.mean()).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def hamming_distance(first: int, second: int) -> int:
    return bin(first ^ second).count("1")


def collect_labeled_images(dataset_dir: Path) -> list[tuple[Path, str]]:
    images: list[tuple[Path, str]] = []
    for label, directory_name in LABEL_DIRECTORIES.items():
        class_dir = dataset_dir / directory_name
        if not class_dir.is_dir():
            raise ValueError(f"Expected class directory does not exist: {class_dir}")
        images.extend((path, label) for path in iter_images(class_dir))
    return sorted(images)


def group_near_duplicates(images: list[tuple[Path, str]], dataset_dir: Path) -> list[LabeledImage]:
    hashes = [average_perceptual_hash(path) for path, _label in images]
    groups = UnionFind(len(images))
    for first_index, first_hash in enumerate(hashes):
        for second_index in range(first_index + 1, len(hashes)):
            if hamming_distance(first_hash, hashes[second_index]) <= NEAR_DUPLICATE_DISTANCE:
                groups.union(first_index, second_index)

    return [
        LabeledImage(
            relative_path=path.relative_to(dataset_dir).as_posix(),
            label=label,
            group=f"hash-group-{groups.find(index)}",
        )
        for index, (path, label) in enumerate(images)
    ]


def _split_indices(labels: list[str], groups: list[str], folds: int) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    indices = np.arange(len(labels))
    return next(splitter.split(indices, labels, groups))


def create_splits(records: list[LabeledImage]) -> dict[str, list[LabeledImage]]:
    labels = [record.label for record in records]
    groups = [record.group for record in records]
    train_validation_indices, test_indices = _split_indices(labels, groups, folds=5)
    train_validation = [records[index] for index in train_validation_indices]
    test = [records[index] for index in test_indices]

    train_indices, validation_indices = _split_indices(
        [record.label for record in train_validation],
        [record.group for record in train_validation],
        folds=4,
    )
    return {
        "train": [train_validation[index] for index in train_indices],
        "validation": [train_validation[index] for index in validation_indices],
        "test": test,
    }


def load_or_create_splits(
    dataset_dir: Path, artifacts_dir: Path, refresh: bool
) -> dict[str, list[LabeledImage]]:
    split_path = artifacts_dir / "grouped_splits.json"
    if split_path.is_file() and not refresh:
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        return {
            split_name: [LabeledImage(**record) for record in records]
            for split_name, records in payload["splits"].items()
        }

    records = group_near_duplicates(collect_labeled_images(dataset_dir), dataset_dir)
    splits = create_splits(records)
    group_sets = {name: {record.group for record in values} for name, values in splits.items()}
    if group_sets["train"] & group_sets["validation"]:
        raise RuntimeError("A duplicate group crosses the train and validation splits.")
    if group_sets["train"] & group_sets["test"] or group_sets["validation"] & group_sets["test"]:
        raise RuntimeError("A duplicate group crosses the test split.")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    split_path.write_text(
        json.dumps({"splits": {name: [asdict(record) for record in values] for name, values in splits.items()}}, indent=2),
        encoding="utf-8",
    )
    return splits


def extract_texts(
    records: list[LabeledImage],
    dataset_dir: Path,
    extractor: EasyOCRExtractor,
    ocr_mode: str,
) -> list[str]:
    variants = OCR_MODES[ocr_mode]
    texts: list[str] = []
    for index, record in enumerate(records, start=1):
        image_path = dataset_dir / record.relative_path
        results = []
        for variant in variants:
            results.extend(extractor.extract_variant(image_path, variant))
        texts.append(model_text(combine_ocr_text(results)))
        if index % 25 == 0:
            print(f"Prepared OCR text for {index}/{len(records)} {ocr_mode} images", flush=True)
    return texts


def fit_model(train_texts: list[str], train_labels: list[str], regularization: float):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    features = vectorizer.fit_transform(train_texts)
    model = LogisticRegression(C=regularization, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)
    model.fit(features, train_labels)
    return vectorizer, model


def predict_with_rules(
    texts: list[str], vectorizer: TfidfVectorizer, model: LogisticRegression, threshold: float
) -> tuple[np.ndarray, list[list[str]], np.ndarray]:
    alcohol_index = list(model.classes_).index("alcohol")
    probabilities = model.predict_proba(vectorizer.transform(texts))[:, alcohol_index]
    exact_matches = [find_strong_exact_references(text) for text in texts]
    predictions = np.array(
        [
            "alcohol" if probability >= threshold or matches else "non_alcohol"
            for probability, matches in zip(probabilities, exact_matches)
        ]
    )
    return predictions, exact_matches, probabilities


def tune_on_validation(
    train_texts: list[str], train_labels: list[str], validation_texts: list[str], validation_labels: list[str]
) -> tuple[float, float, float]:
    best = (-1.0, 0.0, 0.0)
    for regularization in (0.5, 1.0, 2.0):
        vectorizer, model = fit_model(train_texts, train_labels, regularization)
        for threshold in np.arange(0.35, 0.70, 0.05):
            predictions, _matches, _probabilities = predict_with_rules(
                validation_texts, vectorizer, model, float(threshold)
            )
            score = f1_score(validation_labels, predictions, pos_label="alcohol")
            if score > best[0]:
                best = (score, regularization, float(threshold))
    return best


def evaluate_split(
    texts: list[str], labels: list[str], vectorizer: TfidfVectorizer, model: LogisticRegression, threshold: float
) -> dict[str, object]:
    predictions, exact_matches, probabilities = predict_with_rules(texts, vectorizer, model, threshold)
    return {
        "classification_report": classification_report(labels, predictions, output_dict=True, zero_division=0),
        "confusion_matrix_labels": ["alcohol", "non_alcohol"],
        "confusion_matrix": confusion_matrix(labels, predictions, labels=["alcohol", "non_alcohol"]).tolist(),
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist(),
        "strong_exact_matches": exact_matches,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a leakage-safe OCR text classifier.")
    parser.add_argument("dataset_dir", type=Path, help="Directory containing alcohol/ and non_alcohol/.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--ocr-mode", choices=sorted(OCR_MODES), default="adaptive")
    parser.add_argument("--refresh-splits", action="store_true", help="Recompute perceptual-hash groups and splits.")
    parser.add_argument("--splits-only", action="store_true", help="Create or validate splits without running OCR.")
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    splits = load_or_create_splits(arguments.dataset_dir, arguments.artifacts_dir, arguments.refresh_splits)
    split_sizes = {name: len(records) for name, records in splits.items()}
    print(f"Split sizes: {split_sizes}")
    if arguments.splits_only:
        return

    extractor = EasyOCRExtractor(cache_dir=arguments.artifacts_dir / "ocr_cache")
    texts = {
        name: extract_texts(records, arguments.dataset_dir, extractor, arguments.ocr_mode)
        for name, records in splits.items()
    }
    labels = {name: [record.label for record in records] for name, records in splits.items()}
    validation_f1, regularization, threshold = tune_on_validation(
        texts["train"], labels["train"], texts["validation"], labels["validation"]
    )
    vectorizer, model = fit_model(
        texts["train"] + texts["validation"], labels["train"] + labels["validation"], regularization
    )
    test_metrics = evaluate_split(texts["test"], labels["test"], vectorizer, model, threshold)
    summary = {
        "ocr_mode": arguments.ocr_mode,
        "split_sizes": split_sizes,
        "validation_alcohol_f1": validation_f1,
        "selected_regularization": regularization,
        "selected_alcohol_threshold": threshold,
        "test_metrics": test_metrics,
    }
    output_path = arguments.artifacts_dir / "text_model_metrics.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    model_path = arguments.artifacts_dir / "model_bundle.joblib"
    joblib.dump(
        {
            "model": model,
            "vectorizer": vectorizer,
            "threshold": threshold,
            "ocr_mode": arguments.ocr_mode,
        },
        model_path,
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "test_metrics"}, indent=2))
    print(f"Wrote test metrics to {output_path}")
    print(f"Wrote standalone model bundle to {model_path}")


if __name__ == "__main__":
    main()