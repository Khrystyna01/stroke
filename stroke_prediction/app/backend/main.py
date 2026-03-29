# from pathlib import Path
#
# import pandas as pd
# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import RedirectResponse
# from fastapi.staticfiles import StaticFiles
#
# from .model_loader import (
#     get_risk_level,
#     get_top_factors,
#     load_model_and_threshold,
# )
# from .schemas import PatientData, PredictionResponse
#
# app = FastAPI(title="Stroke Risk Prediction API")
#
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[
#         "http://localhost:63342",
#         "http://127.0.0.1:63342",
#         "http://localhost:8000",
#         "http://127.0.0.1:8000",
#     ],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
#
# model, threshold = load_model_and_threshold()
#
# frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
#
# if frontend_dir.exists():
#     app.mount("/static", StaticFiles(directory=frontend_dir), name="static")
#
#
# @app.get("/")
# def root():
#     if frontend_dir.exists() and (frontend_dir / "intro.html").exists():
#         return RedirectResponse(url="/static/intro.html")
#     return {"message": "Stroke Risk Prediction API is running"}
#
#
# @app.get("/health")
# def health():
#     return {
#         "status": "ok",
#         "model_loaded": model is not None,
#         "threshold": round(float(threshold), 2),
#     }
#
#
# @app.post("/predict", response_model=PredictionResponse)
# def predict(data: PatientData):
#     try:
#         payload = data.model_dump()
#
#         sample = pd.DataFrame([payload])
#
#         probability = float(model.predict_proba(sample)[0][1])
#         predicted_class = int(probability >= threshold)
#         probability_percent = round(probability * 100, 2)
#
#         risk_level = get_risk_level(probability_percent)
#         top_factors = get_top_factors(payload)
#
#         return PredictionResponse(
#             probability=round(probability, 4),
#             probability_percent=probability_percent,
#             predicted_class=predicted_class,
#             risk_level=risk_level,
#             threshold=round(float(threshold), 2),
#             top_factors=top_factors,
#         )
#
#     except Exception as e:
#         raise HTTPException(
#             status_code=500,
#             detail=f"Prediction error: {str(e)}"
#         )




from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from .model_loader import (
    get_personalized_shap_factors,
    get_risk_level,
    load_model_and_threshold,
)
from .schemas import PatientData, PredictionResponse

app = FastAPI(title="Stroke Risk Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:63342",
        "http://127.0.0.1:63342",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model, threshold = load_model_and_threshold()

frontend_dir = Path(__file__).resolve().parents[1] / "frontend"

if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def root():
    if frontend_dir.exists() and (frontend_dir / "intro.html").exists():
        return RedirectResponse(url="/static/intro.html")
    return {"message": "Stroke Risk Prediction API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PatientData):
    try:
        payload = data.model_dump()
        sample = pd.DataFrame([payload])

        probability = float(model.predict_proba(sample)[0][1])
        predicted_class = int(probability >= threshold)
        probability_percent = round(probability * 100, 2)

        risk_level = get_risk_level(probability_percent)
        top_factors = get_personalized_shap_factors(model, payload, top_n=5)

        return PredictionResponse(
            probability=round(probability, 4),
            probability_percent=probability_percent,
            predicted_class=predicted_class,
            risk_level=risk_level,
            threshold=round(float(threshold), 2),
            top_factors=top_factors,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")