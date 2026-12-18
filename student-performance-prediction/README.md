# Student Performance Prediction System

An end-to-end machine learning and deep learning web application that predicts student final exam scores, classifies expected grades and academic risk levels, and provides actionable study recommendations.

## Technologies Used
- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor`, `StandardScaler`, `OneHotEncoder`)
- **Deep Learning:** TensorFlow / Keras Sequential Neural Network (with automatic `MLPRegressor` fallback on Python versions without TensorFlow wheels)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Application Development:** Streamlit

## Project Structure
```text
student-performance-prediction/
├── app.py                     # Streamlit multi-tab dashboard & prediction UI
├── requirements.txt           # Python dependencies
├── data/
│   └── student_performance.csv # Generated/cleaned student dataset
├── models/                    # Saved Scikit-learn & Keras artifacts + training_report.json
└── src/
    ├── __init__.py
    ├── data_pipeline.py       # Dataset generation, cleaning, and ColumnTransformer pipeline
    ├── train_models.py        # Trains ML + DL models, evaluates MAE/RMSE/R2, saves artifacts
    └── predictor.py           # Single-record, consensus, and batch inference utilities
```

## Quick Start

1. Activate the virtual environment and train the models:
   ```powershell
   .\.venv\Scripts\python.exe -m src.train_models
   ```
2. Launch the Streamlit application:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
