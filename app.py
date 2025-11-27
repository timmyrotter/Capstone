from __future__ import annotations

import os
from flask import Flask, render_template, request

from services.analog_forecasting import (
    DataNotFoundError,
    find_similar_days,
    load_weather_data,
    predict_severe_weather,
)

app = Flask(__name__)


FEATURE_FIELDS = [
    "cape",
    "surface_temp",
    "dewpoint",
    "wind_shear",
    "humidity",
]


def parse_float(value: str, field_name: str):
    """Convert a form value to float with friendly error messaging."""
    if value is None or value == "":
        raise ValueError(f"{field_name} is required.")
    try:
        return float(value)
    except ValueError as exc:  # pragma: no cover - simple validation
        raise ValueError(f"{field_name} must be a number.") from exc


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    errors = []
    inputs = {}

    for field in FEATURE_FIELDS:
        raw_value = request.form.get(field)
        try:
            inputs[field] = parse_float(raw_value, field.replace("_", " ").title())
        except ValueError as exc:
            errors.append(str(exc))

    if errors:
        return render_template("index.html", errors=errors, previous_inputs=request.form), 400

    csv_path = os.path.join(app.root_path, "data", "weather_sample.csv")

    try:
        df = load_weather_data(csv_path)
    except DataNotFoundError:
        message = "Dataset not found, please add data/weather_sample.csv"
        return render_template("result.html", error=message), 500
    except ValueError as exc:
        return render_template("result.html", error=str(exc)), 500

    similar_days = find_similar_days(df, inputs, k=10)

    if similar_days.empty:
        message = "No valid data rows available to compare."
        return render_template("result.html", error=message), 500

    label, probability = predict_severe_weather(similar_days)

    return render_template(
        "result.html",
        label=label,
        probability=round(probability * 100, 1),
        similar_days=similar_days[[
            "date",
            "location",
            "severe_tomorrow",
            "distance",
        ]],
        inputs=inputs,
    )


if __name__ == "__main__":
    app.run(debug=True)
