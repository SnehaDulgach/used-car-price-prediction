from dataclasses import Field
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from src.pipeline.predict_pipeline import Custom, PredictPipeline

app = FastAPI(title="Used Car Price Predictor")
predict_pipeline = PredictPipeline() 


class CarInput(BaseModel):
    Brand: str
    model: str
    Age: int = Field(ge=0, le=40)
    kmDriven: float = Field(ge=0, le=1_000_000)
    Transmission: Literal["Manual", "Automatic"]
    Owner: Literal["first", "second"]
    FuelType: Literal["Petrol", "Diesel", "Hybrid/CNG"]

class PredictionOutput(BaseModel):
    predicted_price: float

@app.get("/")
def home():
    return {"message": "Used Car Price Predictor API. See /docs for usage."}

@app.post("/predict", response_model=PredictionOutput)
def predict(car: CarInput):
    try:
        data = Custom(**car.model_dump())
        df = data.get_data_as_dataframe()
        price = predict_pipeline.predict(df)
        return {"predicted_price": round(price, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))