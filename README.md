# AeroCast AI 🌍

### Air Pollution–Weather Coupled Forecasting System (Delhi NCR Focus)

**AeroCast AI** is an independent student research prototype that analyzes historical air-quality and weather data to forecast PM2.5 levels one hour ahead.

The platform combines machine learning, historical pollution analysis, explainable model insights and counterfactual weather simulation through an interactive web dashboard.

## 🎯 Project Objectives

- Analyze historical PM2.5 observations across six Delhi NCR monitoring stations.
- Study relationships between weather conditions and air pollution.
- Develop a one-hour-ahead PM2.5 forecasting model.
- Compare model performance against a persistence baseline.
- Analyze historical elevated pollution episodes.
- Explore weather-based what-if scenarios.

## ✨ Key Features

- **PM2.5 Forecasting:** One-hour-ahead forecasting using a calibrated residual XGBoost model.
- **Multi-Station Analysis:** Historical analysis of six monitoring stations.
- **Feature Importance:** Global model feature importance visualization.
- **Pollution Episode Intelligence:** Research-defined elevated pollution episode analysis.
- **Counterfactual Simulator:** Compare baseline and modified-weather predictions.
- **Interactive Dashboard:** Web-based visualization using Flask.

## 📊 Dataset

- **Source:** [Mendeley Data – Delhi NCR Air Quality Dataset](https://data.mendeley.com/datasets/bzhzr9b64v/1)
- **Historical Period:** June 2018 – October 2019
- **Monitoring Stations:** 6
- **Processed Records:** 70,077
- **Target Variable:** PM2.5

### Weather Features

- Air Temperature (AT)
- Atmospheric Pressure (BP)
- Solar Radiation (SR)
- Relative Humidity (RH)
- Wind Speed (WS)
- Wind Direction (WD)

## 🤖 Machine Learning Model

The project uses a calibrated residual XGBoost approach.

The model was evaluated against a persistence baseline using a chronological winter test period.

| Metric | Persistence | Hybrid Model |
|---|---:|---:|
| MAE | 43.17 | 41.11 |
| RMSE | 70.02 | 67.74 |
| R² | 0.7060 | 0.7249 |

The hybrid model achieved a modest improvement over the persistence baseline.

## 🌫️ Historical Pollution Analysis

- Monitoring stations analyzed: 6
- Research-defined elevated episodes: 300
- Elevated station-hours: 37,196
- Elevated percentage: 53.18%

The analysis uses a 24-hour rolling average PM2.5 threshold of 60 µg/m³ and a minimum episode duration of six hours.

These are historical research findings, not official AQI classifications or live pollution alerts.

## 🛠️ Technology Stack

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Plotly
- HTML, CSS and JavaScript
- Bootstrap

## 📁 Project Structure

```text
AeroCast_AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── models/
│
├── notebooks/
├── src/
├── services/
│
├── templates/
│   ├── index.html
│   └── about.html
│
├── static/
│   ├── css/
│   └── js/
│
├── reports/
└── tests/
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AeroCast_AI.git
cd AeroCast_AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

Open your browser at:

```text
http://127.0.0.1:5000/
```

## 🔬 Research Limitations

- The prototype uses historical 2018–2019 observations, not live measurements.
- Forecasting currently focuses on one-hour-ahead PM2.5 prediction.
- PM2.5 prediction is not equivalent to official Indian AQI calculation.
- Counterfactual simulations are model-based what-if scenarios, not causal estimates or actual weather forecasts.
- Prediction uncertainty estimation is a potential future extension.

## 🔮 Future Scope

- Integration of real-time air-quality and weather APIs.
- Expansion to additional cities and monitoring stations.
- Longer forecasting horizons.
- Prediction uncertainty estimation.
- Improved performance during extreme pollution conditions.
- Integration with official AQI information.

## 👨‍💻 Author

**Bibek Panda**  



## 📌 Disclaimer

AeroCast AI is an independent student research prototype developed for academic and research purposes. It is not an official government pollution monitoring or alert system.

## Dataset Attribution

This project uses the historical air-quality dataset published on Mendeley Data:

- **Source:** [Mendeley Data – Air Quality Dataset](https://data.mendeley.com/datasets/bzhzr9b64v/1)
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Licence link:** https://creativecommons.org/licenses/by/4.0/

The dataset has been processed and transformed for model development and research analysis in AeroCast AI. All applicable attribution requirements are acknowledged.