# Analog Weather Forecaster

A simple Flask web app that demonstrates analog forecasting. Enter current conditions (CAPE, temperature, dewpoint, wind shear, humidity) and the app finds similar historical days in a local CSV dataset to estimate the chance of severe weather tomorrow.

## Features
- No database required; all data comes from `data/weather_sample.csv`.
- Graceful handling when the dataset is missing with a clear on-page message.
- Analog search uses standardized features and Euclidean distance to find the closest historical days.
- Probability of severe weather is computed from the next-day outcomes of those analogs.

## Getting started
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Flask app:
   ```bash
   python app.py
   ```
3. Open http://127.0.0.1:5000/ in your browser and submit the form.

## Data
An example dataset is provided at `data/weather_sample.csv` with 30 sample rows. If you want to use your own data, ensure it has the following columns:

- `date`
- `location`
- `cape`
- `surface_temp`
- `dewpoint`
- `wind_shear`
- `humidity`
- `severe_tomorrow` (0 or 1)

If the CSV file is missing or columns are incomplete, the app will show a friendly error message rather than crashing.

## Project structure
- `app.py` — Flask entry point and routes.
- `services/analog_forecasting.py` — data loading, analog search, and prediction logic.
- `templates/` — Jinja2 templates for the pages.
- `static/style.css` — basic styling.
- `data/weather_sample.csv` — example dataset.

## Notes
This project is intended for educational purposes and keeps the implementation intentionally straightforward. Analog forecasting can be expanded with additional features, better distance metrics, or more robust validation as needed.
