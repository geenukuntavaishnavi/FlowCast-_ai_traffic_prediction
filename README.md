# FlowCast: AI-Powered Smart Traffic Flow Prediction Platform

FlowCast is a student-friendly machine-learning project that predicts hourly traffic volume from time and weather features, then presents the prediction in an interactive Streamlit dashboard.

## Features
- Traffic volume regression using Random Forest.
- Congestion category derived from predicted traffic volume.
- Illustrative travel-time estimate for a fixed 10 km trip.
- Hourly and weekly traffic visualizations.
- Model evaluation using MAE, RMSE and R².

## Important data note
The included `generate_data.py` creates **synthetic demo data** so the project can run immediately. It is not real traffic sensor data and must not be presented as real-world evidence. For a stronger portfolio project, replace `data/traffic_data.csv` with a properly licensed real dataset containing the columns listed below, then retrain.

Required columns:
`hour, day_of_week, month, is_weekend, is_holiday, temperature_c, rain_mm, traffic_volume`

## Setup (Windows)
Open Command Prompt or VS Code terminal in this folder.

```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py generate_data.py
py train.py
py -m streamlit run app.py
```

If `py` does not work, try `python` instead. If neither command works, install Python 3 from python.org and enable the option to add Python to PATH.

## Project structure
```text
FlowCast/
├── data/
│   └── traffic_data.csv       # generated demo data
├── models/
│   └── traffic_model.joblib   # trained model
├── outputs/
│   ├── metrics.json
│   └── feature_importance.csv
├── app.py
├── generate_data.py
├── train.py
├── requirements.txt
└── README.md
```

## Model
A RandomForestRegressor is trained with an 80/20 train/test split. The dashboard reports MAE, RMSE and R². These metrics describe performance on the supplied demo dataset unless a real dataset is substituted.

## Limitations / future work
- Validate with real traffic sensor data before making operational claims.
- Train a separate travel-time model using route distance and observed trip times.
- Add accident-risk prediction only after obtaining a suitable, reliable labelled dataset.
- Add location/road-segment features and time-series validation.
