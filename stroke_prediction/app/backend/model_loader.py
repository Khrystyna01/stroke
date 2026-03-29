# import json
# from pathlib import Path
#
# import joblib
#
#
# def get_project_root() -> Path:
#     return Path(__file__).resolve().parents[2]
#
#
# def load_model_and_threshold():
#     project_root = get_project_root()
#
#     model_path = project_root / "models" / "random_forest.joblib"
#     threshold_path = (
#         project_root
#         / "artifacts"
#         / "results"
#         / "random_forest"
#         / "selected_threshold.json"
#     )
#
#     model = joblib.load(model_path)
#
#     with open(threshold_path, "r", encoding="utf-8") as f:
#         threshold = json.load(f)["selected_threshold"]
#
#     return model, threshold
#
#
# def get_risk_level(probability_percent: float) -> str:
#     if probability_percent < 30:
#         return "Низький ризик"
#     elif probability_percent < 60:
#         return "Середній ризик"
#     return "Високий ризик"
#
#
# def get_top_factors(data: dict) -> list[str]:
#     factors = []
#
#     if data["age"] >= 60:
#         factors.append("Підвищений вік")
#     if data["hypertension"] == 1:
#         factors.append("Наявність гіпертензії")
#     if data["heart_disease"] == 1:
#         factors.append("Наявність серцевих захворювань")
#     if data["avg_glucose_level"] >= 125:
#         factors.append("Підвищений рівень глюкози")
#     if data["bmi"] >= 30:
#         factors.append("Підвищений BMI")
#     if data["smoking_status"] == "smokes":
#         factors.append("Куріння")
#
#     if not factors:
#         factors.append("Явно виражених факторів високого ризику не виявлено")
#
#     return factors
#
#
#



from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"


def load_model_and_threshold():
    model_path = MODELS_DIR / "random_forest.joblib"
    threshold_path = MODELS_DIR / "random_forest_threshold.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)

    if threshold_path.exists():
        threshold = joblib.load(threshold_path)
    else:
        threshold = 0.4

    return model, float(threshold)


def get_risk_level(probability_percent: float) -> str:
    if probability_percent < 30:
        return "Низький ризик"
    if probability_percent < 60:
        return "Середній ризик"
    return "Високий ризик"


def _human_feature_name(feature_name: str) -> str:
    if feature_name.startswith("num__age"):
        return "Вік"
    if feature_name.startswith("num__hypertension"):
        return "Гіпертензія"
    if feature_name.startswith("num__heart_disease"):
        return "Серцеві захворювання"
    if feature_name.startswith("num__avg_glucose_level"):
        return "Рівень глюкози"
    if feature_name.startswith("num__bmi"):
        return "Індекс маси тіла"

    if "smoking_status_" in feature_name:
        return "Статус куріння"

    return feature_name


def _normalize_smoking_value(raw_value) -> str:
    if raw_value == "never smoked":
        return "ніколи не курив(ла)"
    if raw_value == "formerly smoked":
        return "раніше курив(ла)"
    if raw_value == "smokes":
        return "курить"
    if raw_value == "Unknown":
        return "невідомо"
    return str(raw_value)


def _human_explanation(group_name: str, raw_value, shap_value: float) -> str:
    if group_name == "Вік":
        return f"Вік пацієнта ({raw_value}) підвищує оцінений ризик інсульту."

    if group_name == "Гіпертензія":
        return "Наявність гіпертензії підвищує оцінений ризик інсульту."

    if group_name == "Серцеві захворювання":
        return "Наявність серцевих захворювань підвищує оцінений ризик інсульту."

    if group_name == "Рівень глюкози":
        return f"Підвищений рівень глюкози ({raw_value}) підвищує оцінений ризик інсульту."

    if group_name == "Індекс маси тіла":
        return f"Індекс маси тіла ({raw_value}) підвищує оцінений ризик інсульту."

    if group_name == "Статус куріння":
        smoking_text = _normalize_smoking_value(raw_value)
        return f"Статус куріння ({smoking_text}) підвищує оцінений ризик інсульту."

    return f"Фактор '{group_name}' підвищує оцінений ризик інсульту."


def _get_raw_value_for_group(group_name: str, payload: dict):
    if group_name == "Вік":
        return payload.get("age")
    if group_name == "Гіпертензія":
        return payload.get("hypertension")
    if group_name == "Серцеві захворювання":
        return payload.get("heart_disease")
    if group_name == "Рівень глюкози":
        return payload.get("avg_glucose_level")
    if group_name == "Індекс маси тіла":
        return payload.get("bmi")
    if group_name == "Статус куріння":
        return payload.get("smoking_status")
    return None


def get_personalized_shap_factors(model_pipeline, payload: dict, top_n: int = 6) -> list[dict]:
    sample = pd.DataFrame([payload])

    preprocessor = model_pipeline.named_steps["preprocessor"]
    classifier = model_pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(sample)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        instance_shap = np.array(shap_values[1][0], dtype=float)
    else:
        shap_array = np.array(shap_values, dtype=float)

        if shap_array.ndim == 3:
            # shape може бути (n_samples, n_features, n_classes)
            if shap_array.shape[2] >= 2:
                instance_shap = shap_array[0, :, 1]
            else:
                instance_shap = shap_array[0, :, 0]
        elif shap_array.ndim == 2:
            instance_shap = shap_array[0]
        else:
            raise ValueError(f"Unexpected SHAP output shape: {shap_array.shape}")

    grouped_shap = {}

    for feature_name, shap_value in zip(feature_names, instance_shap):
        group_name = _human_feature_name(feature_name)

        if group_name not in grouped_shap:
            grouped_shap[group_name] = 0.0

        grouped_shap[group_name] += float(shap_value)

    allowed_features = {
        "Вік",
        "Рівень глюкози",
        "Індекс маси тіла",
        "Статус куріння",
        "Серцеві захворювання",
        "Гіпертензія",
    }

    results = []

    for group_name, total_shap in grouped_shap.items():
        if group_name not in allowed_features:
            continue

        # залишаємо тільки ті фактори, які підвищують ризик
        if total_shap <= 0:
            continue

        raw_value = _get_raw_value_for_group(group_name, payload)

        if group_name == "Статус куріння":
            display_value = _normalize_smoking_value(raw_value)
        elif group_name in {"Вік", "Рівень глюкози", "Індекс маси тіла"} and raw_value is not None:
            display_value = round(float(raw_value), 2)
        elif group_name in {"Гіпертензія", "Серцеві захворювання"}:
            display_value = "Так" if int(raw_value) == 1 else "Ні"
        else:
            display_value = raw_value

        results.append(
            {
                "feature": group_name,
                "value": display_value,
                "shap_value": round(float(total_shap), 4),
                "impact": "positive",
                "description": _human_explanation(group_name, raw_value, total_shap),
            }
        )

    results.sort(key=lambda x: x["shap_value"], reverse=True)
    return results[:top_n]