from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = ["cape", "surface_temp", "dewpoint", "wind_shear", "humidity"]
LABEL_COLUMN = "severe_tomorrow"


class DataNotFoundError(FileNotFoundError):
    """Raised when the expected CSV dataset cannot be located."""


@dataclass
class AnalogResult:
    """Container for analog search results."""

    similar_days: pd.DataFrame
    label: str
    probability: float


def load_weather_data(csv_path: str) -> pd.DataFrame:
    """Load and clean historical weather data.

    Parameters
    ----------
    csv_path: str
        Path to the weather CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for analysis.

    Raises
    ------
    DataNotFoundError
        If the CSV file cannot be found.
    ValueError
        If required columns are missing or the file cannot be read.
    """

    if not os.path.exists(csv_path):
        raise DataNotFoundError(f"Dataset not found at {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:  # pragma: no cover - I/O errors
        raise ValueError(f"Unable to read CSV: {exc}") from exc

    missing_columns = [col for col in FEATURE_COLUMNS + [LABEL_COLUMN] if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")

    # Ensure numeric types and drop rows missing any key values
    for col in FEATURE_COLUMNS + [LABEL_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    cleaned = df.dropna(subset=FEATURE_COLUMNS + [LABEL_COLUMN]).copy()

    # Keep relevant columns only for simplicity. If optional columns like
    # `date` or `location` are missing, proceed without raising a KeyError.
    optional_columns = [col for col in ["date", "location"] if col in cleaned.columns]
    columns_to_keep = optional_columns + FEATURE_COLUMNS + [LABEL_COLUMN]
    cleaned = cleaned[columns_to_keep]

    return cleaned


def _validate_input_features(input_features: Dict[str, float]) -> Dict[str, float]:
    """Validate that all required features are present and numeric."""
    missing = [f for f in FEATURE_COLUMNS if f not in input_features]
    if missing:
        raise ValueError(f"Missing input features: {', '.join(missing)}")

    validated = {}
    for feature in FEATURE_COLUMNS:
        try:
            validated[feature] = float(input_features[feature])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature {feature} must be numeric") from exc
    return validated


def find_similar_days(df: pd.DataFrame, input_features: Dict[str, float], k: int = 10) -> pd.DataFrame:
    """Find the k most similar historical days using Euclidean distance.

    The features are standardized so that each variable contributes equally to
    the distance calculation.
    """

    validated_features = _validate_input_features(input_features)

    feature_matrix = df[FEATURE_COLUMNS].astype(float)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_matrix)
    input_vector = np.array([[validated_features[col] for col in FEATURE_COLUMNS]], dtype=float)
    scaled_input = scaler.transform(input_vector)

    distances = np.linalg.norm(scaled_features - scaled_input, axis=1)

    results = df.copy()
    results["distance"] = distances
    k = min(k, len(results)) if len(results) > 0 else 0
    sorted_results = results.sort_values("distance").head(k).reset_index(drop=True)

    return sorted_results


def predict_severe_weather(similar_days_df: pd.DataFrame) -> Tuple[str, float]:
    """Predict the likelihood of severe weather based on analog days."""
    if similar_days_df.empty:
        raise ValueError("No similar days provided for prediction")

    probability = similar_days_df[LABEL_COLUMN].mean()
    label = (
        "Likely severe weather tomorrow" if probability >= 0.5 else "Unlikely severe weather tomorrow"
    )
    return label, float(probability)


def analyze_with_analogs(df: pd.DataFrame, input_features: Dict[str, float], k: int = 10) -> AnalogResult:
    """Convenience wrapper to get similar days and prediction together."""
    similar_days = find_similar_days(df, input_features, k=k)
    label, probability = predict_severe_weather(similar_days)
    return AnalogResult(similar_days=similar_days, label=label, probability=probability)
