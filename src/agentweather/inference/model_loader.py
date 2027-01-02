import json
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_ROOT / "models"


def load_model(filename: str):
    path = MODELS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return joblib.load(path)


def load_schema(filename: str):
    path = MODELS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Schema not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_model_registry():
    return {
        "temperature": load_model("temperature_random_forest.pkl"),
        "humidity": load_model("humidity_random_forest.pkl"),
        "pm25": load_model("pm25_ridge.pkl"),
        "precipitation": load_model("precipitation_sarimax.pkl"),
        "wind_speed": load_model("wind_speed_ridge.pkl"),
        "wind_direction_sin": load_model("wind_direction_sin_ridge.pkl"),
        "wind_direction_cos": load_model("wind_direction_cos_ridge.pkl"),
        "uv": load_model("uv_random_forest.pkl"),
    }