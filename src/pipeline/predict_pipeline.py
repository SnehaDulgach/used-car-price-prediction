import sys 
from src.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.utils import load_object
import numpy as np
import pandas as pd

class Custom: 
    def __init__(self, Brand, model, Age, kmDriven, Transmission, Owner, FuelType):
        self.Brand = Brand
        self.model = model
        self.Age = Age
        self.kmDriven = kmDriven
        self.Transmission = Transmission
        self.Owner = Owner
        self.FuelType = FuelType

    def get_data_as_dataframe(self):
        try: 
            return pd.DataFrame([{
                "Brand": self.Brand,
                "model": self.model,
                "Age": self.Age,
                "kmDriven": self.kmDriven,
                "Transmission": self.Transmission,
                "Owner": self.Owner,
                "FuelType": self.FuelType
            }])
        except Exception as e:
            raise CustomException(e, sys)

class PredictPipeline:
    def __init__(self):
        self.preprocessor = load_object("artifacts/preprocessor.pkl")
        self.model = load_object("artifacts/model.pkl")

    def predict(self, input_df: pd.DataFrame) -> float:
        try:
            pp = self.preprocessor
            df = input_df.copy()

            # same steps as data_transformation.py, applied to one row
            df["model"] = df["model"].where(df["model"].isin(pp["common_models"]), "Other")
            df["model"] = df["model"].map(pp["model_mapping"])

            df["Brand"] = df["Brand"].map(pp["brand_mapping"])
            df["Brand"] = df["Brand"].fillna(pp["brand_median_rank"])

            df["Owner"] = df["Owner"].map(pp["owner_mapping"])

            encoded = pp["ohe"].transform(df[pp["nominal_col"]])
            encoded_df = pd.DataFrame(encoded, columns=pp["ohe"].get_feature_names_out(pp["nominal_col"]), index=df.index)
            df = pd.concat([df.drop(columns=pp["nominal_col"]), encoded_df], axis=1)

            df = df[pp["feature_order"]]  # enforce exact column order the scaler/model expect
            scaled = pp["scaler"].transform(df)

            log_pred = self.model.predict(scaled)[0]
            return float(np.exp(log_pred) - 1)  # inverse of log(price + 1)
        except Exception as e:
            raise CustomException(e, sys)