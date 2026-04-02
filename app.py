from __future__ import annotations

import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

FEATURE_COLUMNS = [
    "site area",
    "water consumption",
    "recycling rate",
    "utilisation rate",
    "air qality index",
    "issue reolution time",
    "resident count",
    "structure type_Industrial",
    "structure type_Mixed-use",
    "structure type_Residential",
]

NUMERIC_FIELDS = [
    {"name": "site_area", "label": "Site Area", "unit": "sq ft", "min": 500, "max": 5000, "step": 0.01, "placeholder": "2757.78"},
    {"name": "water_consumption", "label": "Water Consumption", "unit": "liters/day", "min": 1000, "max": 10894, "step": 0.01, "placeholder": "3494.06"},
    {"name": "recycling_rate", "label": "Recycling Rate", "unit": "%", "min": 10, "max": 90, "step": 0.01, "placeholder": "49.60"},
    {"name": "utilisation_rate", "label": "Utilisation Rate", "unit": "%", "min": 30, "max": 100, "step": 0.01, "placeholder": "64.84"},
    {"name": "aqi", "label": "Air Quality Index", "unit": "AQI", "min": 0, "max": 200, "step": 0.01, "placeholder": "99.47"},
    {"name": "issue_time", "label": "Issue Resolution Time", "unit": "hours", "min": 1, "max": 72, "step": 0.01, "placeholder": "36.40"},
    {"name": "resident_count", "label": "Resident Count", "unit": "people", "min": 0, "max": 489, "step": 0.01, "placeholder": "85.57"},
]

STRUCTURE_OPTIONS = ["Commercial", "Industrial", "Mixed-use", "Residential"]
INPUT_FEATURE_COUNT = 8
DISPLAY_MODEL_NAME = "Random Forest Regressor"
PREDICTION_SCALE_MIN = 500.0
PREDICTION_SCALE_MAX = 6500.0

DEFAULT_FORM_DATA = {
    "site_area": "2757.78",
    "structure_type": "Commercial",
    "water_consumption": "3494.06",
    "recycling_rate": "49.60",
    "utilisation_rate": "64.84",
    "aqi": "99.47",
    "issue_time": "36.40",
    "resident_count": "85.57",
}

GRAPH_CARDS = [
    {
        "title": "Feature Importance",
        "eyebrow": "Model Signals",
        "image": "graphs/feature-importance.png",
        "description": "This chart highlights which input variables have the strongest influence on the prediction pipeline. It helps users quickly see which property and operational factors matter most when estimating electricity cost.",
    },
    {
        "title": "Water Consumption vs Electricity Cost",
        "eyebrow": "Usage Relationship",
        "image": "graphs/water-vs-cost.png",
        "description": "The scatter plot compares water usage with the final electricity cost target. It gives a direct view of how resource consumption trends may move together across the original dataset.",
    },
    {
        "title": "Resident Count vs Electricity Cost",
        "eyebrow": "Occupancy Impact",
        "image": "graphs/resident-vs-cost.png",
        "description": "This visual shows how occupancy levels relate to the electricity bill. It is useful for spotting whether heavier site usage tends to push predicted cost upward.",
    },
    {
        "title": "Heatmap of Correlation",
        "eyebrow": "Feature Correlation",
        "image": "graphs/correlation-heatmap.png",
        "description": "The correlation heatmap reveals how numeric variables interact with one another inside the training data. Stronger colors make it easier to spot positive and negative relationships before modeling.",
    },
    {
        "title": "Model Comparison",
        "eyebrow": "Algorithm Benchmark",
        "image": "graphs/model-comparison.png",
        "description": "This graph compares the R2 score of multiple regression models tested in the notebook. It gives a fast summary of which algorithm family performed best during experimentation.",
    },
    {
        "title": "Bias Variance Graph",
        "eyebrow": "Train vs Test",
        "image": "graphs/bias-variance-graph.png",
        "description": "The training and testing scores are placed side by side to show model stability. It helps explain whether a candidate model is underfitting, balanced, or starting to overfit the data.",
    },
    {
        "title": "Actual vs Predicted Cost",
        "eyebrow": "Prediction Fit",
        "image": "graphs/actual-vs-predicted.png",
        "description": "This comparison plots real target values against the model's predictions. Points closer to the reference line indicate a stronger fit and more reliable estimation behavior.",
    },
    {
        "title": "Distribution of Electricity Cost",
        "eyebrow": "Target Distribution",
        "image": "graphs/distribution-of-electricity-cost.png",
        "description": "The histogram shows how electricity cost values are spread across the dataset. It gives users a better sense of the common bill range and the presence of low or high-cost clusters.",
    },
    {
        "title": "Random Forest Bias-Variance Tradeoff",
        "eyebrow": "Complexity Curve",
        "image": "graphs/random-forest-bias-variance-tradeoff.png",
        "description": "This graph tracks train and test error as the number of trees changes in the Random Forest model. It is useful for understanding how model complexity affects generalization quality.",
    },
    {
        "title": "Permutation Feature Importance",
        "eyebrow": "Importance Validation",
        "image": "graphs/permutation-feature-importance.png",
        "description": "Permutation importance measures how much performance drops when each feature is disturbed. It offers another way to validate which inputs are truly important to the final prediction.",
    },
]


def load_artifacts():
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)
    with SCALER_PATH.open("rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, scaler


MODEL, SCALER = load_artifacts()


def clean_training_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Mirror the notebook's cleanup steps for future retraining use."""
    cleaned = dataframe.copy()
    numeric_columns = cleaned.select_dtypes(include="number").columns
    category_columns = cleaned.select_dtypes(include="object").columns
    cleaned[numeric_columns] = cleaned[numeric_columns].fillna(cleaned[numeric_columns].mean())
    cleaned[category_columns] = cleaned[category_columns].fillna(cleaned[category_columns].mode().iloc[0])
    return cleaned.drop_duplicates()


def remove_outliers_iqr(dataframe: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    filtered = dataframe.copy()
    for column in numeric_columns:
        first_quartile = filtered[column].quantile(0.25)
        third_quartile = filtered[column].quantile(0.75)
        iqr = third_quartile - first_quartile
        lower_bound = first_quartile - 1.5 * iqr
        upper_bound = third_quartile + 1.5 * iqr
        filtered = filtered[(filtered[column] >= lower_bound) & (filtered[column] <= upper_bound)]
    return filtered


def encode_structure_type(dataframe: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(dataframe, columns=["structure type"], drop_first=True)


def get_form_data(source=None) -> dict[str, str]:
    data = DEFAULT_FORM_DATA.copy()
    if source:
        for key in data:
            value = source.get(key)
            if value not in (None, ""):
                data[key] = value
    return data


def validate_form(form_data) -> tuple[dict[str, float | str], list[str]]:
    errors = []
    cleaned = {}

    for field in NUMERIC_FIELDS:
        raw_value = form_data.get(field["name"], "").strip()
        if not raw_value:
            errors.append(f"{field['label']} is required.")
            continue

        try:
            numeric_value = float(raw_value)
        except ValueError:
            errors.append(f"{field['label']} must be a valid number.")
            continue

        if numeric_value < field["min"] or numeric_value > field["max"]:
            errors.append(f"{field['label']} must be between {field['min']} and {field['max']} {field['unit']}.")
            continue

        cleaned[field["name"]] = numeric_value

    structure_type = form_data.get("structure_type", "").strip()
    if structure_type not in STRUCTURE_OPTIONS:
        errors.append("Please choose a valid structure type.")
    else:
        cleaned["structure_type"] = structure_type

    return cleaned, errors


def get_default_cleaned_input() -> dict[str, float | str]:
    cleaned: dict[str, float | str] = {
        field["name"]: float(DEFAULT_FORM_DATA[field["name"]])
        for field in NUMERIC_FIELDS
    }
    cleaned["structure_type"] = DEFAULT_FORM_DATA["structure_type"]
    return cleaned


def build_feature_frame(cleaned_input: dict[str, float | str]) -> pd.DataFrame:
    structure_type = str(cleaned_input["structure_type"])
    payload = {
        "site area": cleaned_input["site_area"],
        "water consumption": cleaned_input["water_consumption"],
        "recycling rate": cleaned_input["recycling_rate"],
        "utilisation rate": cleaned_input["utilisation_rate"],
        "air qality index": cleaned_input["aqi"],
        "issue reolution time": cleaned_input["issue_time"],
        "resident count": cleaned_input["resident_count"],
        "structure type_Industrial": 1 if structure_type == "Industrial" else 0,
        "structure type_Mixed-use": 1 if structure_type == "Mixed-use" else 0,
        "structure type_Residential": 1 if structure_type == "Residential" else 0,
    }
    return pd.DataFrame([[payload[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


def predict_electricity_cost(cleaned_input: dict[str, float | str]) -> float:
    feature_frame = build_feature_frame(cleaned_input)
    scaled_features = SCALER.transform(feature_frame)
    return float(MODEL.predict(scaled_features)[0])


def interpret_prediction(prediction: float) -> str:
    if prediction < 2000:
        return "This estimate suggests an energy-efficient profile with comparatively low operating cost."
    if prediction < 4000:
        return "This estimate falls in a balanced usage band, which is typical for moderately active properties."
    return "This estimate points to higher energy demand, so efficiency improvements could reduce long-term cost."


def format_currency(amount: float) -> str:
    return f"Rs {amount:,.2f}"


def get_prediction_ratio(prediction: float) -> float:
    span = PREDICTION_SCALE_MAX - PREDICTION_SCALE_MIN
    if span <= 0:
        return 0.0
    normalized = ((prediction - PREDICTION_SCALE_MIN) / span) * 100
    return max(0.0, min(100.0, normalized))


def describe_prediction_band(prediction: float) -> dict[str, str]:
    if prediction < 2000:
        return {
            "band_key": "efficient",
            "band_label": "Efficient Load",
            "status_note": "The estimate is running near the lower end of the notebook's learned cost range.",
        }
    if prediction < 4000:
        return {
            "band_key": "balanced",
            "band_label": "Balanced Load",
            "status_note": "The estimate sits inside the most typical operating band from the training distribution.",
        }
    if prediction < 5500:
        return {
            "band_key": "elevated",
            "band_label": "Elevated Load",
            "status_note": "The live reading is climbing above the dataset midpoint and reflects stronger overall demand.",
        }
    return {
        "band_key": "peak",
        "band_label": "Peak Load",
        "status_note": "The estimate is approaching the upper edge of the original electricity-cost range.",
    }


def build_meter_state(prediction: float | None) -> dict[str, str | float]:
    if prediction is None:
        return {
            "prediction_value": None,
            "prediction_display": "Rs --",
            "prediction_ratio": 0.0,
            "prediction_ratio_display": "--%",
            "band_key": "idle",
            "band_label": "Waiting for valid inputs",
            "interpretation": "Complete the form with valid values to unlock the live electricity bill predictor meter.",
            "status_note": "The gauge updates automatically as soon as every field has a valid value.",
            "scale_min_display": format_currency(PREDICTION_SCALE_MIN),
            "scale_max_display": format_currency(PREDICTION_SCALE_MAX),
        }

    ratio = round(get_prediction_ratio(prediction), 1)
    band = describe_prediction_band(prediction)
    return {
        "prediction_value": round(prediction, 2),
        "prediction_display": format_currency(prediction),
        "prediction_ratio": ratio,
        "prediction_ratio_display": f"{round(ratio)}%",
        "band_key": band["band_key"],
        "band_label": band["band_label"],
        "interpretation": interpret_prediction(prediction),
        "status_note": band["status_note"],
        "scale_min_display": format_currency(PREDICTION_SCALE_MIN),
        "scale_max_display": format_currency(PREDICTION_SCALE_MAX),
    }


def get_model_name() -> str:
    return DISPLAY_MODEL_NAME


def common_template_data() -> dict:
    return {
        "numeric_fields": NUMERIC_FIELDS,
        "structure_options": STRUCTURE_OPTIONS,
        "model_name": get_model_name(),
        "feature_count": len(FEATURE_COLUMNS),
        "input_feature_count": INPUT_FEATURE_COUNT,
    }


@app.route("/")
def home():
    return render_template("index.html", active_page="home", **common_template_data())


@app.route("/predict", methods=["GET", "POST"])
def predict():
    form_data = get_form_data(request.form if request.method == "POST" else None)
    prediction_value = None
    prediction_display = None
    interpretation = None
    errors = []
    meter_state = build_meter_state(predict_electricity_cost(get_default_cleaned_input()))

    if request.method == "POST":
        cleaned_input, errors = validate_form(request.form)
        if not errors:
            try:
                prediction_value = predict_electricity_cost(cleaned_input)
                prediction_display = format_currency(prediction_value)
                interpretation = interpret_prediction(prediction_value)
                meter_state = build_meter_state(prediction_value)
            except Exception:
                errors.append("Prediction could not be completed with the submitted values. Please review the form and try again.")
                meter_state = build_meter_state(None)
        else:
            meter_state = build_meter_state(None)

    return render_template(
        "predict.html",
        active_page="predict",
        form_data=form_data,
        prediction_value=prediction_value,
        prediction_display=prediction_display,
        interpretation=interpretation,
        meter_state=meter_state,
        errors=errors,
        **common_template_data(),
    )


@app.route("/api/live-predict", methods=["POST"])
def live_predict():
    payload = request.get_json(silent=True) or request.form
    cleaned_input, errors = validate_form(payload)

    if errors:
        return jsonify({"ok": False, "errors": errors}), 400

    try:
        prediction_value = predict_electricity_cost(cleaned_input)
    except Exception:
        return jsonify(
            {
                "ok": False,
                "errors": ["Prediction could not be completed with the submitted values. Please review the form and try again."],
            }
        ), 500

    return jsonify({"ok": True, **build_meter_state(prediction_value)})


@app.route("/about")
def about():
    return render_template("about.html", active_page="about", **common_template_data())


@app.route("/graphs")
def graphs():
    return render_template(
        "graphs.html",
        active_page="graphs",
        graph_cards=GRAPH_CARDS,
        graph_count=len(GRAPH_CARDS),
        notebook_source="electronic11.ipynb",
        **common_template_data(),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
