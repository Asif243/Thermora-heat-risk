
from pathlib import Path
from datetime import date

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="THERMORA | Heat Risk Monitoring",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "thermora_heat_risk_model.pkl"
DATA_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "thermora_cleaned_dataset.csv"
)

CITIES = [
    "Lahore",
    "Islamabad",
    "Karachi",
    "Faisalabad",
    "Multan",
    "Peshawar",
    "Quetta",
    "Hyderabad"
]

HEAT_THRESHOLD = 40

FEATURE_COLUMNS = [
    "Temperature_Max",
    "Temperature_Min",
    "Temperature_Mean",
    "Relative_Humidity",
    "Dew_Point",
    "Wind_Speed_Max",
    "Precipitation",
    "Cloud_Cover",
    "City",
    "Month_Sin",
    "Month_Cos",
    "Day_Sin",
    "Day_Cos"
]


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FA;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #12304A;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748B;
        font-size: 15px;
        margin-top: 4px;
    }

    .section-title {
        color: #12304A;
        font-size: 23px;
        font-weight: 700;
        margin-top: 15px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #E2E8F0;
        padding: 16px;
        border-radius: 12px;
    }

    .info-note {
        background-color: #EAF2F8;
        padding: 14px;
        border-radius: 9px;
        color: #23445F;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD MODEL AND DATA
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "Date",
        "Temperature_Max",
        "Temperature_Min",
        "Temperature_Mean",
        "Relative_Humidity",
        "Dew_Point",
        "Wind_Speed_Max",
        "Precipitation",
        "Cloud_Cover",
        "City"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {missing}"
        )

    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )

    numeric_columns = [
        column for column in required_columns
        if column not in ["Date", "City"]
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data["City"] = data["City"].astype("string")

    data = data.dropna(
        subset=required_columns
    ).copy()

    data = data[
        data["City"].isin(CITIES)
    ].copy()

    data = data.sort_values(
        ["City", "Date"]
    ).reset_index(drop=True)

    # Derive next-day high-temperature risk
    data["Next_Day_Max_Temp"] = (
        data.groupby("City")["Temperature_Max"].shift(-1)
    )

    data["Next_Date"] = (
        data.groupby("City")["Date"].shift(-1)
    )

    consecutive = (
        data["Next_Date"]
        == data["Date"] + pd.Timedelta(days=1)
    )

    data = data[consecutive].copy()

    data["Heat_Risk"] = (
        data["Next_Day_Max_Temp"] >= HEAT_THRESHOLD
    ).astype(int)

    return data


# ============================================================
# 4. CHECK REQUIRED FILES
# ============================================================

try:
    model = load_model()
    df = load_data()

except Exception as error:
    st.error(
        "THERMORA could not load its required files. "
        "Please check the model and dataset paths."
    )
    st.code(str(error))
    st.stop()


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🌡️ THERMORA")

st.sidebar.caption(
    "Urban Heat Risk Prediction and Monitoring System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview Dashboard",
        "Heat Risk Prediction",
        "City Monitoring",
        "About & Methodology"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")
st.sidebar.write("**Cities:** 8 Pakistani cities")
st.sidebar.write("**Data period:** 2021–2025")
st.sidebar.write("**Risk threshold:** 40°C")
st.sidebar.write("**Final model:** Logistic Regression")

st.sidebar.divider()

st.sidebar.caption(
    "THERMORA | Academic Data Science Project"
)


# ============================================================
# 6. OVERVIEW DASHBOARD
# ============================================================

if page == "Overview Dashboard":

    st.markdown(
        '<p class="main-title">THERMORA</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'Urban Heat Risk Prediction and Monitoring System'
        '</p>',
        unsafe_allow_html=True
    )

    st.divider()

    total_records = len(df)
    total_cities = df["City"].nunique()
    high_risk = int(df["Heat_Risk"].sum())
    risk_percentage = (
        high_risk / total_records * 100
        if total_records else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Weather Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Monitored Cities",
        total_cities
    )

    col3.metric(
        "High-Risk Days",
        f"{high_risk:,}"
    )

    col4.metric(
        "High-Risk Percentage",
        f"{risk_percentage:.2f}%"
    )

    st.markdown(
        '<p class="section-title">Historical Temperature Trends</p>',
        unsafe_allow_html=True
    )

    city_options = ["All Cities"] + CITIES

    selected_city = st.selectbox(
        "Select city",
        city_options
    )

    chart_data = df.copy()

    if selected_city != "All Cities":
        chart_data = chart_data[
            chart_data["City"] == selected_city
        ]

    daily_trend = (
        chart_data.groupby("Date")["Temperature_Max"]
        .mean()
        .reset_index()
    )

    fig = px.line(
        daily_trend,
        x="Date",
        y="Temperature_Max",
        title="Daily Maximum Temperature",
        labels={
            "Date": "Date",
            "Temperature_Max": "Maximum Temperature (°C)"
        }
    )

    fig.add_hline(
        y=HEAT_THRESHOLD,
        line_dash="dash",
        line_color="red",
        annotation_text="40°C Risk Threshold"
    )

    fig.update_layout(
        template="plotly_white",
        height=420
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:
        risk_by_city = (
            df.groupby("City")["Heat_Risk"]
            .sum()
            .reset_index()
            .sort_values("Heat_Risk", ascending=False)
        )

        fig_city = px.bar(
            risk_by_city,
            x="City",
            y="Heat_Risk",
            title="High-Heat-Risk Days by City",
            labels={
                "Heat_Risk": "High-Risk Records",
                "City": "City"
            },
            color="Heat_Risk",
            color_continuous_scale="OrRd"
        )

        fig_city.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig_city,
            use_container_width=True
        )

    with col2:
        risk_distribution = (
            df["Heat_Risk"]
            .value_counts()
            .rename(index={
                0: "Normal Day",
                1: "High Heat Risk"
            })
            .reset_index()
        )

        risk_distribution.columns = [
            "Risk Category", "Records"
        ]

        fig_pie = px.pie(
            risk_distribution,
            names="Risk Category",
            values="Records",
            title="Historical Heat-Risk Distribution",
            hole=0.45
        )

        fig_pie.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    st.info(
        "Historical risk labels indicate whether the following "
        "day's maximum temperature reached 40°C. They are not "
        "live weather observations."
    )


# ============================================================
# 7. HEAT RISK PREDICTION
# ============================================================

elif page == "Heat Risk Prediction":

    st.markdown(
        '<p class="main-title">Next-Day Heat Risk Prediction</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        "Enter current-day weather conditions to estimate "
        "whether the following day's maximum temperature "
        "will reach 40°C."
    )

    st.divider()

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            city = st.selectbox(
                "Select City",
                CITIES
            )

            prediction_date = st.date_input(
                "Weather observation date",
                value=date.today()
            )

            temp_max = st.number_input(
                "Maximum Temperature (°C)",
                min_value=-20.0,
                max_value=60.0,
                value=38.0,
                step=0.5
            )

            temp_min = st.number_input(
                "Minimum Temperature (°C)",
                min_value=-30.0,
                max_value=50.0,
                value=27.0,
                step=0.5
            )

            temp_mean = st.number_input(
                "Mean Temperature (°C)",
                min_value=-25.0,
                max_value=55.0,
                value=32.5,
                step=0.5
            )

        with col2:

            humidity = st.number_input(
                "Relative Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=55.0,
                step=1.0
            )

            dew_point = st.number_input(
                "Dew Point (°C)",
                min_value=-40.0,
                max_value=45.0,
                value=20.0,
                step=0.5
            )

            wind_speed = st.number_input(
                "Maximum Wind Speed",
                min_value=0.0,
                max_value=150.0,
                value=12.0,
                step=0.5
            )

            precipitation = st.number_input(
                "Precipitation (mm)",
                min_value=0.0,
                max_value=500.0,
                value=0.0,
                step=0.5
            )

            cloud_cover = st.number_input(
                "Cloud Cover (%)",
                min_value=0.0,
                max_value=100.0,
                value=25.0,
                step=1.0
            )

        submitted = st.form_submit_button(
            "Predict Next-Day Heat Risk",
            use_container_width=True
        )

    if submitted:

        errors = []

        if temp_min > temp_max:
            errors.append(
                "Minimum temperature cannot exceed maximum temperature."
            )

        if not temp_min <= temp_mean <= temp_max:
            errors.append(
                "Mean temperature must be between minimum "
                "and maximum temperatures."
            )

        if dew_point > temp_mean:
            errors.append(
                "Dew point should not exceed mean temperature."
            )

        if errors:
            for error in errors:
                st.error(error)

        else:

            month = prediction_date.month
            day_of_year = prediction_date.timetuple().tm_yday

            input_data = pd.DataFrame([{
                "Temperature_Max": temp_max,
                "Temperature_Min": temp_min,
                "Temperature_Mean": temp_mean,
                "Relative_Humidity": humidity,
                "Dew_Point": dew_point,
                "Wind_Speed_Max": wind_speed,
                "Precipitation": precipitation,
                "Cloud_Cover": cloud_cover,
                "City": city,
                "Month_Sin": np.sin(2 * np.pi * month / 12),
                "Month_Cos": np.cos(2 * np.pi * month / 12),
                "Day_Sin": np.sin(2 * np.pi * day_of_year / 365.25),
                "Day_Cos": np.cos(2 * np.pi * day_of_year / 365.25)
            }])

            input_data = input_data[FEATURE_COLUMNS]

            try:

                prediction = int(
                    model.predict(input_data)[0]
                )

                probability = float(
                    model.predict_proba(input_data)[0][1]
                )

                st.divider()

                st.subheader(
                    "Prediction Result"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "High Heat Risk Probability",
                    f"{probability * 100:.2f}%"
                )

                col2.metric(
                    "Prediction",
                    "High Heat Risk" if prediction == 1
                    else "Normal Day"
                )

                if prediction == 1:
                    st.error(
                        "High Heat Risk: The model predicts "
                        "that the next day's maximum temperature "
                        "may reach or exceed 40°C."
                    )
                else:
                    st.success(
                        "Normal Day: The model predicts that "
                        "the next day's maximum temperature "
                        "will remain below 40°C."
                    )

                st.caption(
                    "This is a model-estimated probability, "
                    "not a guaranteed weather forecast. "
                    "It is based on the historical training data "
                    "and the supplied weather inputs."
                )

                probability_chart = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        title={
                            "text": "Estimated High-Risk Probability"
                        },
                        number={"suffix": "%"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#D97706"},
                            "steps": [
                                {
                                    "range": [0, 50],
                                    "color": "#DCEFE4"
                                },
                                {
                                    "range": [50, 100],
                                    "color": "#FCE8D5"
                                }
                            ]
                        }
                    )
                )

                st.plotly_chart(
                    probability_chart,
                    use_container_width=True
                )

            except Exception as error:

                st.error(
                    "Prediction could not be generated. "
                    "Please verify the input and model files."
                )

                st.code(str(error))


# ============================================================
# 8. CITY MONITORING
# ============================================================

elif page == "City Monitoring":

    st.markdown(
        '<p class="main-title">City Monitoring</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore historical weather and heat-risk patterns "
        "across the eight monitored Pakistani cities."
    )

    selected_city = st.selectbox(
        "Choose a city",
        CITIES
    )

    city_df = df[
        df["City"] == selected_city
    ].copy()

    if city_df.empty:
        st.warning(
            "No historical records are available for this city."
        )
    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Average Maximum Temperature",
            f"{city_df['Temperature_Max'].mean():.2f} °C"
        )

        col2.metric(
            "Highest Maximum Temperature",
            f"{city_df['Temperature_Max'].max():.2f} °C"
        )

        col3.metric(
            "High-Risk Records",
            int(city_df["Heat_Risk"].sum())
        )

        fig = px.line(
            city_df,
            x="Date",
            y="Temperature_Max",
            title=f"{selected_city} - Maximum Temperature Trend"
        )

        fig.add_hline(
            y=HEAT_THRESHOLD,
            line_dash="dash",
            line_color="red",
            annotation_text="40°C Threshold"
        )

        fig.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        monthly = (
            city_df.assign(
                Month=city_df["Date"].dt.month
            )
            .groupby("Month")["Temperature_Max"]
            .mean()
            .reset_index()
        )

        fig_monthly = px.bar(
            monthly,
            x="Month",
            y="Temperature_Max",
            title="Average Maximum Temperature by Month"
        )

        fig_monthly.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig_monthly,
            use_container_width=True
        )

        st.subheader("Historical Records")

        st.dataframe(
            city_df[
                [
                    "Date",
                    "Temperature_Max",
                    "Temperature_Min",
                    "Temperature_Mean",
                    "Relative_Humidity",
                    "Heat_Risk"
                ]
            ].sort_values("Date", ascending=False),
            use_container_width=True
        )


# ============================================================
# 9. ABOUT AND METHODOLOGY
# ============================================================

elif page == "About & Methodology":

    st.markdown(
        '<p class="main-title">About THERMORA</p>',
        unsafe_allow_html=True
    )

    st.write(
        """
        THERMORA is an urban heat-risk prediction and monitoring
        system designed to analyze historical weather patterns
        and predict next-day high-temperature risk across
        eight major Pakistani cities.
        """
    )

    st.divider()

    st.subheader("Data Sources")

    st.markdown("""
    - **Open-Meteo Historical Weather API:** Historical
      meteorological observations and weather variables.
    - **NASA POWER Daily API:** Historical meteorological
      data used in the project's data collection process.

    The project dataset covers 2021–2025 and includes
    eight Pakistani cities.
    """)

    st.subheader("Machine Learning Methodology")

    st.markdown("""
    - Data cleaning and exploratory data analysis.
    - Feature selection and cyclical date feature engineering.
    - Comparison of Logistic Regression, Random Forest,
      and Support Vector Machine.
    - Five-fold chronological cross-validation.
    - Hyperparameter tuning using GridSearchCV.
    - Final model: Tuned Logistic Regression.
    """)

    st.subheader("Model Performance")

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "PR-AUC",
            "Balanced Accuracy"
        ],
        "Test Result": [
            "94.71%",
            "63.43%",
            "95.75%",
            "76.31%",
            "92.13%",
            "95.18%"
        ]
    })

    st.dataframe(
        metrics,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Risk Definition")

    st.info(
        "For this project, a high-heat-risk day is defined "
        "as a day when the next day's maximum temperature "
        "is equal to or greater than 40°C. This is a "
        "project-defined threshold, not a universal medical "
        "or official heat-health warning standard."
    )

    st.subheader("Model Limitations")

    st.markdown("""
    1. High-risk observations are a minority of the dataset.
    2. Weather patterns vary across cities.
    3. Karachi and Quetta have very limited high-risk examples.
    4. The model uses a limited set of weather variables.
    5. Historical patterns may not represent future extreme events.
    6. The model predicts a temperature threshold, not direct
       health impacts or complete heatwave conditions.
    7. Predictions depend on the accuracy and relevance of
       user-provided weather inputs.
    """)

    st.warning(
        "THERMORA is an academic prediction prototype. "
        "It should not replace official weather forecasts "
        "or public health warnings."
    )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B;">
        <b>THERMORA</b> | Urban Heat Risk Prediction and Monitoring System
        <br>
        Academic Data Science Project | 2026
    </div>
    """,
    unsafe_allow_html=True
)
