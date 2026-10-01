"""OCR and transparent alcohol-reference classification for the assignment."""

from __future__ import annotations

import re
import unicodedata
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from rapidfuzz import fuzz


ALCOHOL_TERMS = frozenset(
    {
        "alcohol",
        "alcoholic",
        "ale",
        "beer",
        "bourbon",
        "brandy",
        "champagne",
        "chardonnay",
        "cider",
        "cocktail",
        "cognac",
        "gin",
        "lager",
        "liquor",
        "martini",
        "mezcal",
        "mojito",
        "prosecco",
        "rum",
        "sangria",
        "scotch",
        "stout",
        "tequila",
        "vodka",
        "whiskey",
        "whisky",
        "wine",
        "winery",
    }
)

ALCOHOL_PHRASES = frozenset(
    {
        "absolut",
        "bacardi",
        "baileys",
        "budweiser",
        "captain morgan",
        "coors",
        "corona",
        "distillery",
        "grey goose",
        "guinness",
        "heineken",
        "hennessy",
        "jack daniels",
        "jameson",
        "johnnie walker",
        "johnny walker",
        "modelo",
        "patron",
        "smirnoff",
        "stella artois",
        "tanqueray",
    }
)

LEET_TRANSLATIONS = (
    str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}),
    str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}),
)
FUZZY_THRESHOLD = 85.0
MIN_FUZZY_TERM_LENGTH = 5


@dataclass(frozen=True)
class OCRResult:
    """Text and confidence returned by one OCR detection."""

    text: str
    confidence: float


@dataclass(frozen=True)
class ImageClassification:
    """Prediction and OCR evidence produced for one input image."""

    prediction: str
    matches: list[str]
    ocr_text: str
    variants_used: list[str]


def normalise_text(text: str, translation: dict[int, str] | None = None) -> str:
    """Normalize OCR text while retaining word boundaries for matching."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    if translation is not None:
        ascii_text = ascii_text.translate(translation)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", ascii_text.lower())).strip()


STRONG_EXACT_REFERENCES = frozenset(
    reference
    for reference in ALCOHOL_TERMS | ALCOHOL_PHRASES
    if len(normalise_text(reference).replace(" ", "")) >= 5
)


def normalised_variants(text: str) -> set[str]:
    """Return alternatives for ambiguous OCR substitutions such as 1 -> i or l."""
    return {normalise_text(text, translation) for translation in LEET_TRANSLATIONS}


def _reference_vocabulary() -> tuple[str, ...]:
    return tuple(sorted(ALCOHOL_TERMS | ALCOHOL_PHRASES))


def find_alcohol_references(text: str) -> list[str]:
    """Return exact, separator-tolerant, and bounded fuzzy alcohol references."""
    variants = normalised_variants(text)
    compact_variants = {variant.replace(" ", "") for variant in variants}
    matches: set[str] = set()
    vocabulary = _reference_vocabulary()

    for reference in vocabulary:
        normalised_reference = normalise_text(reference)
        compact_reference = normalised_reference.replace(" ", "")
        exact_token_match = any(
            normalised_reference in variant.split() for variant in variants
        )
        exact_phrase_match = any(
            f" {normalised_reference} " in f" {variant} " for variant in variants
        )
        separated_term_match = len(compact_reference) >= MIN_FUZZY_TERM_LENGTH and any(
            compact_reference in compact for compact in compact_variants
        )
        if exact_token_match or exact_phrase_match or separated_term_match:
            matches.add(reference)

    for reference in vocabulary:
        if reference in matches:
            continue
        compact_reference = normalise_text(reference).replace(" ", "")
        if len(compact_reference) < MIN_FUZZY_TERM_LENGTH:
            continue
        candidates = {
            token.replace(" ", "")
            for variant in variants
            for token in variant.split()
            if len(token) >= MIN_FUZZY_TERM_LENGTH - 1
        }
        if any(fuzz.ratio(compact_reference, candidate) >= FUZZY_THRESHOLD for candidate in candidates):
            matches.add(reference)

    return sorted(matches)


def find_strong_exact_references(text: str) -> list[str]:
    """Return specific exact references suitable as transparent model overrides."""
    variants = normalised_variants(text)
    matches: set[str] = set()
    for reference in STRONG_EXACT_REFERENCES:
        normalised_reference = normalise_text(reference)
        compact_reference = normalised_reference.replace(" ", "")
        if any(
            normalised_reference in variant.split()
            or f" {normalised_reference} " in f" {variant} "
            or compact_reference in variant.replace(" ", "")
            for variant in variants
        ):
            matches.add(reference)
    return sorted(matches)


def model_text(raw_text: str) -> str:
    """Prepare OCR text for the character model with common OCR substitutions."""
    return " ".join(sorted(normalised_variants(raw_text)))


def predict_with_model_bundle(raw_text: str, model_bundle: dict) -> tuple[str, list[str], float]:
    """Predict from serialized text-model components and exact-match overrides."""
    vectorizer = model_bundle["vectorizer"]
    model = model_bundle["model"]
    threshold = float(model_bundle["threshold"])
    alcohol_index = list(model.classes_).index("alcohol")
    probability = float(model.predict_proba(vectorizer.transform([model_text(raw_text)]))[0, alcohol_index])
    matches = find_strong_exact_references(raw_text)
    prediction = "alcohol" if probability >= threshold or matches else "non_alcohol"
    return prediction, matches, probability


def classify_text(text: str) -> tuple[str, list[str]]:
    """Classify OCR text using explicit domain terms and return matched evidence."""
    matches = find_alcohol_references(text)
    return ("alcohol" if matches else "non_alcohol"), matches


class EasyOCRExtractor:
    """Lazy CPU-only EasyOCR wrapper so non-OCR CLI operations remain usable."""

    def __init__(
        self,
        languages: Sequence[str] = ("en",),
        cache_dir: Path | None = None,
    ) -> None:
        self.languages = list(languages)
        self.cache_dir = cache_dir
        self._reader = None

    @property
    def reader(self):
        if self._reader is None:
            try:
                import easyocr
            except ImportError as error:
                raise RuntimeError(
                    "EasyOCR is not installed. Run: python -m pip install -r requirements.txt"
                ) from error
            self._reader = easyocr.Reader(self.languages, gpu=False, verbose=False)
        return self._reader

    @staticmethod
    def _image_variants(image: Image.Image) -> dict[str, Image.Image]:
        """Create OCR views for ordinary, mirrored, and low-contrast text."""
        original = image.convert("RGB")
        enhanced = ImageOps.autocontrast(
            ImageEnhance.Contrast(ImageEnhance.Color(original).enhance(1.8)).enhance(1.5)
        )
        return {
            "original": original,
            "mirrored": ImageOps.mirror(original),
            "enhanced": enhanced,
            "mirrored_enhanced": ImageOps.mirror(enhanced),
        }

    def _cache_path(self, image_path: Path, variant_name: str) -> Path | None:
        if self.cache_dir is None:
            return None
        metadata = image_path.stat()
        cache_key = f"{image_path.resolve()}:{metadata.st_size}:{metadata.st_mtime_ns}:{variant_name}"
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def extract_variant(self, image_path: Path, variant_name: str) -> list[OCRResult]:
        """Extract one cached OCR view of an image."""
        cache_path = self._cache_path(image_path, variant_name)
        if cache_path is not None and cache_path.is_file():
            cached_results = json.loads(cache_path.read_text(encoding="utf-8"))
            return [OCRResult(**result) for result in cached_results]

        with Image.open(image_path) as image:
            variants = self._image_variants(image)
            if variant_name not in variants:
                raise ValueError(f"Unknown OCR image variant: {variant_name}")
            detections = self.reader.readtext(
                np.asarray(variants[variant_name]), detail=1, paragraph=False
            )
            results = [
                OCRResult(text=str(text), confidence=float(confidence))
                for _box, text, confidence in detections
                if str(text).strip()
            ]
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps([result.__dict__ for result in results]), encoding="utf-8"
            )
        return results

    def extract(self, image_path: Path) -> list[OCRResult]:
        """Retain the original-only extraction API for simple callers."""
        return self.extract_variant(image_path, "original")


def combine_ocr_text(results: Iterable[OCRResult]) -> str:
    """Combine OCR detections in reader order for downstream classification."""
    return " ".join(result.text for result in results)


def classify_image(image_path: Path, extractor: EasyOCRExtractor) -> ImageClassification:
    """Classify with only the extra OCR work required for unresolved images."""
    results = extractor.extract_variant(image_path, "original")
    variants_used = ["original"]
    ocr_text = combine_ocr_text(results)
    prediction, matches = classify_text(ocr_text)
    if prediction == "alcohol":
        return ImageClassification(prediction, matches, ocr_text, variants_used)

    fallback_variants = ["mirrored_enhanced"]
    if not results:
        fallback_variants.insert(0, "enhanced")

    for variant_name in fallback_variants:
        results.extend(extractor.extract_variant(image_path, variant_name))
        variants_used.append(variant_name)
        ocr_text = combine_ocr_text(results)
        prediction, matches = classify_text(ocr_text)
        if prediction == "alcohol":
            break

    return ImageClassification(prediction, matches, ocr_text, variants_used)