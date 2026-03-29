import json
import joblib
import pandas as pd
from pathlib import Path


def get_risk_level(probability_percent: float) -> str:
    if probability_percent < 30:
        return "Низький ризик"
    elif probability_percent < 60:
        return "Середній ризик"
    else:
        return "Високий ризик"


def main():
    project_root = Path(__file__).resolve().parent.parent

    model_path = project_root / "models" / "random_forest.joblib"
    threshold_path = (
        project_root
        / "artifacts"
        / "results"
        / "random_forest"
        / "selected_threshold.json"
    )

    model = joblib.load(model_path)

    with open(threshold_path, "r", encoding="utf-8") as f:
        threshold = json.load(f)["selected_threshold"]

    sample = pd.DataFrame([
        {
            "gender": "Female",
            "age": 77.0,
            "hypertension": 1,
            "heart_disease": 1,
            "ever_married": "Yes",
            "work_type": "Private",
            "Residence_type": "Urban",
            "avg_glucose_level": 96.0,
            "bmi": 28.5,
            "smoking_status": "smokes",
        }
    ])

    proba = model.predict_proba(sample)[0][1]
    pred = int(proba >= threshold)

    probability_percent = proba * 100
    risk_level = get_risk_level(probability_percent)

    print("Приклад пацієнта:")
    print(sample)

    print(f"\nЙмовірність інсульту: {proba:.4f}")
    print(f"Ймовірність у відсотках: {probability_percent:.2f}%")
    print(f"Поріг класифікації: {threshold:.2f}")
    print(f"Прогнозований клас: {pred}")
    print(f"Рівень ризику: {risk_level}")


if __name__ == "__main__":
    main()