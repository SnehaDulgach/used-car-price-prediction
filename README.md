# Used Car Price Prediction

End-to-end ML project predicting used car resale prices from listing data (~9,582 listings) — cleaning, EDA, hypothesis testing, model comparison, and a deployed FastAPI service.

**Live API:** [used-car-price-predictor](https://used-car-price-prediction-0iw0.onrender.com/docs)
*(Free-tier hosting — first request after inactivity may take 30–60s to wake up.)*

## Dataset

[Used Car Data](https://www.kaggle.com/datasets/mohitkumar282/used-car-dataset) — ~9,582 used car listings.

## Highlights

- Cleaned raw data from 9,582 → 8,454 rows, catching issues standard outlier detection missed (e.g. a km-per-year plausibility check that found data-entry errors invisible to IQR/z-score methods)
- Validated EDA findings with formal hypothesis tests (t-tests, Kruskal-Wallis, Spearman correlation), choosing tests based on variable type and distribution shape
- Compared 7 models; selected **Random Forest** (test R² = 0.872) over linear models (R² = 0.807) for better handling of the non-linear price relationships the linear models' residuals revealed
- Built as a modular, reproducible pipeline (not notebook-only) and deployed as a live API

## Tech Stack
Python · pandas · scikit-learn · SciPy · FastAPI · Render

## Project Structure
notebooks/ → 01_data_cleaning, 02_eda, 03_hypothesis_testing, 04_modelling
src/components/ → data_ingestion, data_transformation, model_trainer
src/pipeline/ → train_pipeline, predict_pipeline
src/app.py → FastAPI service


## Run Locally
```bash
git clone <your-repo-url>
cd CarPricePredictor
pip install -r requirements.txt
python src/pipeline/train_pipeline.py
uvicorn src.app:app --reload
```
Visit `http://127.0.0.1:8000/docs`

## API Example
```bash
curl -X POST "[your-render-url]/predict" \
  -H "Content-Type: application/json" \
  -d '{"Brand": "Maruti Suzuki", "model": "Swift", "Age": 5, "kmDriven": 45000, "Transmission": "Manual", "Owner": "first", "FuelType": "Petrol"}'
```
→ `{"predicted_price": 581439.07}`
