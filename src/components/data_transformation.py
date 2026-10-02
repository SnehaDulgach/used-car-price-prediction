import os
import sys

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from dataclasses import dataclass

@dataclass
@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join('artifacts', 'preprocessor.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Read train and test data completed")

            #Log-transform the AskPrice column 
            train_df["log_price"] = np.log(train_df["AskPrice"] + 1)
            test_df["log_price"] = np.log(test_df["AskPrice"] + 1)

            # Drop unnecessary columns
            drop_cols = ["PostedDate", "AdditionInfo", "AskPrice", "Year"]
            train_df.drop(columns=drop_cols, inplace=True)
            test_df.drop(columns=drop_cols, inplace=True)
            logging.info("Dropped PostedDate, AdditionInfo, and AskPrice columns from train and test data")

            target_column = "log_price"
            X_train = train_df.drop(columns=[target_column])
            X_test = test_df.drop(columns=[target_column])
            y_train = train_df[target_column]
            y_test = test_df[target_column]

            #keeping a copy with the target attached, for group-based mapping - Train data only
            train_with_target = train_df.copy()
            train_with_target[target_column] = y_train

            # Bucket rare 'model' categories, fit TRAIN only 
            model_counts_train = X_train['model'].value_counts()
            common_models = model_counts_train[model_counts_train > 5].index 

            def bucket_model(series):
                return series.where(series.isin(common_models), 'Other')

            X_train['model'] = bucket_model(X_train['model'])
            X_test['model'] = bucket_model(X_test['model'])
            train_with_target['model'] = bucket_model(train_with_target['model'])

            model_mapping = {
                model : i
                for i, model in enumerate(
                    train_with_target.groupby('model')[target_column].median().sort_values().index, start=1
                )
            }

            X_train['model'] = X_train['model'].map(model_mapping)
            X_test['model'] = X_test['model'].map(model_mapping)
            logging.info("Encoded 'model' with median-target rank + Other bucket")

            # Target encode Brand (median rank), fit on TRAIN only
            brand_mapping = {
                brand : i
                for i, brand in enumerate(
                    train_with_target.groupby('Brand')[target_column].median().sort_values().index, start=1
                )
            }
            X_train['Brand'] = X_train['Brand'].map(brand_mapping)
            X_test['Brand'] = X_test['Brand'].map(brand_mapping)

            # Unseen brands in test set fall back to median rank
            brand_median_rank = pd.Series(brand_mapping).median()
            X_test['Brand'] = X_test['Brand'].fillna(brand_median_rank)
            logging.info("Encoded 'Brand' with median-target rank, unseen brands in test set fall back to median rank")

            # ordinal encode owner 
            owner_mapping = { "first": 1, "second": 2}
            X_train['Owner'] = X_train['Owner'].map(owner_mapping)
            X_test['Owner'] = X_test['Owner'].map(owner_mapping)
            logging.info("Encoded 'Owner' with ordinal mapping")

            # One-hot encode Transmission, FuelType
            nominal_col = ['Transmission', 'FuelType']
            ohe = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)

            encode_train = ohe.fit_transform(X_train[nominal_col])
            encode_test = ohe.transform(X_test[nominal_col])

            encode_train = pd.DataFrame(encode_train, columns=ohe.get_feature_names_out(nominal_col), index=X_train.index)
            encode_test = pd.DataFrame(encode_test, columns=ohe.get_feature_names_out(nominal_col), index=X_test.index)

            X_train = pd.concat([X_train.drop(columns=nominal_col), encode_train], axis=1)
            X_test = pd.concat([X_test.drop(columns=nominal_col), encode_test], axis=1)
            logging.info(f"One-hot encoded {nominal_col} -> {list(ohe.get_feature_names_out(nominal_col))}")

            # Scale all features     
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            logging.info("Applied StandardScaler to train and test data")

            train_arr = np.c_[X_train_scaled, np.array(y_train)]
            test_arr = np.c_[X_test_scaled, np.array(y_test)]

            # Bundle everything needed to repeat this exact transform at inference time 
            preprocessing_artifacts = {
                "scaler": scaler,
                "ohe": ohe,
                "nominal_col": nominal_col,
                "brand_mapping": brand_mapping,
                "model_mapping": model_mapping,
                "owner_mapping": owner_mapping,
                "common_models": common_models,
                "brand_median_rank": brand_median_rank,
                "feature_order": list(X_train.columns),
            }

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_artifacts,
            )
            logging.info("Saved preprocessing artifacts object")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)