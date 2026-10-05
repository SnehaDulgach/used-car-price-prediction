import os 
import sys 
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_model

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                "Linear Regression": LinearRegression(),
                "Ridge Regression": Ridge(alpha=10),
                "Lasso Regression": Lasso(alpha = 0.0001),
                "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.1), 
                "Decision Tree": DecisionTreeRegressor(splitter='best', max_features='log2', max_depth=10, criterion='poisson'),
                "KNN": KNeighborsRegressor(weights='distance', p=1, n_neighbors=10, metric='minkowski', algorithm='ball_tree'),
                "Random Forest": RandomForestRegressor(n_estimators=700, min_samples_split=3, max_features=7, max_depth=9, criterion='squared_error'),
            }


            model_report: dict = evaluate_model(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, models=models)

            for name, scores in model_report.items():
                logging.info(f"{name}: train R2={scores['train_r2']:.4f}, test R2={scores['test_r2']:.4f}")

            best_model_name = max(model_report, key=lambda name: model_report[name]["test_r2"])
            best_model_score = model_report[best_model_name]["test_r2"]
            best_model = models[best_model_name]

            if best_model_score < 0.6:
                raise CustomException("No best model found with an acceptable R2 score", sys)

            logging.info(f"Best model: {best_model_name} (test R2 = {best_model_score:.4f})")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            return best_model_name, best_model_score

        except Exception as e:
            raise CustomException(e, sys)