
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Agricultural Irrigation Prediction API"
)

model = joblib.load("models/production_model.pkl")

class IrrigationInput(BaseModel):

    field_area: float = Field(gt=0)
    crop_type: str
    soil_moisture: float = Field(ge=0, le=100)
    temperature: float
    humidity: float = Field(ge=0, le=100)
    rainfall: float = Field(ge=0)
    wind_speed: float = Field(ge=0)

def create_features(data):

    df = pd.DataFrame([data])

    df["moisture_deficit"] = (
        100 - df["soil_moisture"]
    )

    df["weather_demand"] = (
        0.5 * df["temperature"]
        - 0.15 * df["humidity"]
        + 0.3 * df["wind_speed"]
        - 0.2 * df["rainfall"]
    )

    crop_factors = {
        "Rice": 1.2,
        "Wheat": 0.9,
        "Maize": 1.0
    }

    if df["crop_type"].iloc[0] not in crop_factors:
        raise ValueError("Invalid crop type")

    df["crop_water_factor"] = (
        df["crop_type"].map(crop_factors)
    )

    return df

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: IrrigationInput):

    try:
        features = create_features(
            data.model_dump()
        )

        prediction = model.predict(features)[0]

        return {
            "irrigation_requirement_litres": round(
                max(0, float(prediction)), 2
            ),
            "unit": "litres"
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
