# Thermora-heat-risk
Urban Heat Risk Prediction and Monitoring System

# THERMORA
## Urban Heat Risk Prediction and Monitoring System

THERMORA is a machine-learning-based application that analyzes
historical weather patterns and predicts next-day high-temperature
risk across eight Pakistani cities.

### Features
- Interactive weather and heat-risk dashboard
- Next-day heat-risk prediction
- City-wise historical weather monitoring
- Temperature and risk-distribution charts
- Data source and model limitation documentation
- Input validation and error handling

### Technologies
- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- Plotly
- Joblib

### Dataset
Historical weather data covering 2021–2025 for:
Lahore, Islamabad, Karachi, Faisalabad, Multan,
Peshawar, Quetta and Hyderabad.

Data collection sources:
- Open-Meteo Historical Weather API
- NASA POWER Daily API

### Machine Learning
Three models were compared:
- Logistic Regression
- Random Forest
- Support Vector Machine

The tuned Logistic Regression model was selected
as the final model.

### Model Evaluation
- Accuracy: 94.71%
- Precision: 63.43%
- Recall: 95.75%
- F1-score: 76.31%
- PR-AUC: 92.13%
- Balanced Accuracy: 95.18%

### Run Locally

Install dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

### Model Limitations
The model uses a project-defined 40°C threshold,
has imbalanced high-risk observations, and may be
less reliable for cities with very few high-risk
examples. It is an academic prototype and does
not replace official weather warnings.
