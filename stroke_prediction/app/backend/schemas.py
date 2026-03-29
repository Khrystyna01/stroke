# from pydantic import BaseModel
#
#
# class PatientData(BaseModel):
#     gender: str
#     age: float
#     hypertension: int
#     heart_disease: int
#     ever_married: str
#     work_type: str
#     Residence_type: str
#     avg_glucose_level: float
#     bmi: float
#     smoking_status: str
#
#
# class PredictionResponse(BaseModel):
#     probability: float
#     probability_percent: float
#     predicted_class: int
#     risk_level: str
#     threshold: float
#     top_factors: list[str]
#
#
#
#



from pydantic import BaseModel
from typing import List, Any


class PatientData(BaseModel):
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    Residence_type: str
    avg_glucose_level: float
    bmi: float
    smoking_status: str


class ShapFactor(BaseModel):
    feature: str
    value: Any
    shap_value: float
    impact: str
    description: str


class PredictionResponse(BaseModel):
    probability: float
    probability_percent: float
    predicted_class: int
    risk_level: str
    threshold: float
    top_factors: List[ShapFactor]