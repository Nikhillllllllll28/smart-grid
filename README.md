# Smart Grid ML System

Production-ready ML pipeline for load and renewable forecasting plus grid stability and fault classification with a FastAPI backend and optional Streamlit UI.

## Setup

```bash
pip install -r api/requirements.txt
```

## Train Models

```bash
python training/train_forecasting.py --data_dir ./data --out_dir ./artifacts
python training/train_classification.py --data_dir ./data --out_dir ./artifacts
```

Optional calibration:

```bash
python training/train_classification.py --data_dir ./data --out_dir ./artifacts --calibrate
```

## Evaluate

```bash
python training/evaluate.py --data_dir ./data --artifacts_dir ./artifacts
```

## Run API

```bash
uvicorn api.main:app --reload
```

Endpoints:
- `POST /predict/load`
- `POST /predict/renewables?target=solar|wind`
- `POST /predict/stability`
- `POST /predict/fault`
- `POST /explain/stability`

Example payload:

```json
{
  "samples": [
    {
      "Timestamp": "2024-01-01 00:00:00",
      "Bus_ID": "1",
      "Active_Power_Load_MW": 12.3
    }
  ]
}
```

## Streamlit UI (Optional)

```bash
streamlit run ui/app.py
```

Set API base URL if needed:

```bash
set API_URL=http://localhost:8000
```

## Artifacts

Saved models and metrics are written to `./artifacts`:
- `load_forecast_model.pkl`
- `solar_forecast_model.pkl`
- `wind_forecast_model.pkl`
- `stability_classifier.pkl`
- `fault_classifier.pkl`
