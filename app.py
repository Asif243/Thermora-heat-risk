from pathlib import Path
from datetime import date

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PAGE CONFIGURATION AND PROJECT SETTINGS
# ============================================================

st.set_page_config(
    page_title="THERMORA | Urban Heat Intelligence",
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
    "Lahore", "Islamabad", "Karachi", "Faisalabad",
    "Multan", "Peshawar", "Quetta", "Hyderabad"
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

NAVIGATION = {
    "WORKSPACE": [
        "Overview Dashboard",
        "Heat Risk Prediction",
        "City Monitoring",
        "Analytics & Insights"
    ],
    "INFORMATION": [
        "Data & Methodology",
        "About THERMORA"
    ]
}


# ============================================================
# 2. GLOBAL DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #F8F7F2;
        color: #1C3A50;
    }

    [data-testid="stHeader"] {
        background: rgba(248, 247, 242, 0.94);
    }

    [data-testid="stSidebar"] {
        background: #14283D;
        border-right: 1px solid #233B53;
    }

    [data-testid="stSidebar"] * {
        color: #F8F7F2;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 9px 12px;
        border-radius: 9px;
        margin: 3px 0;
        font-weight: 500;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #1C3A50;
    }

    [data-testid="stSidebar"] hr {
        border-color: #3A5067;
    }

    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 2px 18px 2px;
    }

    .brand-icon {
        width: 43px;
        height: 43px;
        border-radius: 13px;
        background: #D99542;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #14283D;
        font-size: 10px;
        letter-spacing: -0.4px;
        font-weight: 800;
    }

    .brand-name {
        color: #FFFFFF;
        font-size: 21px;
        font-weight: 800;
        letter-spacing: 1.1px;
        line-height: 1.15;
    }

    .brand-sub {
        color: #C7D0D8;
        font-size: 9px;
        letter-spacing: 1.5px;
        margin-top: 4px;
    }

    .eyebrow {
        color: #BC7540;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .page-title {
        color: #1C3A50;
        font-size: clamp(25px, 3vw, 34px);
        font-weight: 800;
        letter-spacing: -0.8px;
        line-height: 1.2;
        margin: 0;
    }

    .page-subtitle {
        color: #667787;
        font-size: 14px;
        margin-top: 7px;
        margin-bottom: 20px;
    }

    .section-heading {
        color: #1C3A50;
        font-size: 19px;
        font-weight: 700;
        margin: 15px 0 4px 0;
    }

    .section-caption {
        color: #667787;
        font-size: 12px;
        margin-bottom: 12px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E4E8E9;
        border-radius: 13px;
        padding: 17px 18px;
        box-shadow: 0 3px 12px rgba(16, 36, 58, 0.035);
    }

    div[data-testid="stMetricLabel"] {
        color: #667787;
        font-size: 12px;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #1C3A50;
        font-weight: 800;
    }

    div[data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #E4E8E9;
        border-radius: 15px;
        padding: 20px;
    }

    .info-panel {
        background: #EAF1F7;
        border: 1px solid #D8E4EF;
        border-radius: 12px;
        padding: 14px 16px;
        color: #294861;
        font-size: 13px;
    }

    .result-card {
        background: #FFFFFF;
        border: 1px solid #E4E8E9;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 3px 12px rgba(16, 36, 58, 0.035);
    }

    .result-label {
        color: #667787;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
    }

    .result-value {
        color: #1C3A50;
        font-size: 27px;
        font-weight: 800;
        margin-top: 5px;
    }

    .risk-high {
        color: #C74747;
    }

    .risk-normal {
        color: #27845A;
    }

    .small-muted {
        color: #667787;
        font-size: 12px;
    }

    .footer {
        text-align: center;
        color: #87939C;
        font-size: 11px;
        padding: 24px 0 8px 0;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: #D99542;
        color: #FFFFFF;
        border: 0;
        border-radius: 9px;
        font-weight: 700;
        min-height: 43px;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: #BC7540;
        color: #FFFFFF;
        border: 0;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E4E8E9;
        border-radius: 12px;
        overflow: hidden;
    }

    @media (max-width: 768px) {
        .page-title { font-size: 25px; }
        .page-subtitle { font-size: 13px; }
    }

    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. DATA AND MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not found at: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file was not found at: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "Date", "Temperature_Max", "Temperature_Min",
        "Temperature_Mean", "Relative_Humidity", "Dew_Point",
        "Wind_Speed_Max", "Precipitation", "Cloud_Cover", "City"
    ]

    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    numeric_columns = [
        column for column in required_columns
        if column not in ["Date", "City"]
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["City"] = data["City"].astype("string")
    data = data.dropna(subset=required_columns).copy()
    data = data[data["City"].isin(CITIES)].copy()
    data = data.sort_values(["City", "Date"]).reset_index(drop=True)

    data["Next_Day_Max_Temp"] = (
        data.groupby("City")["Temperature_Max"].shift(-1)
    )
    data["Next_Date"] = data.groupby("City")["Date"].shift(-1)

    consecutive_days = (
        data["Next_Date"] == data["Date"] + pd.Timedelta(days=1)
    )
    data = data[consecutive_days].copy()

    data["Heat_Risk"] = (
        data["Next_Day_Max_Temp"] >= HEAT_THRESHOLD
    ).astype(int)

    return data


try:
    model = load_model()
    df = load_data()
except Exception as error:
    st.error(
        "THERMORA could not load its model or dataset. "
        "Check that the required files exist in the expected folders."
    )
    with st.expander("Technical details"):
        st.exception(error)
    st.stop()


# ============================================================
# 4. REUSABLE DISPLAY HELPERS
# ============================================================

def page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="eyebrow">{eyebrow}</div>
        <h1 class="page-title">{title}</h1>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def section_header(title, caption=None):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def style_chart(fig, height=370):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans, sans-serif", color="#667787", size=12),
        title_font=dict(size=15, color="#1C3A50"),
        margin=dict(l=15, r=15, t=55, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#14283D", font_color="#FFFFFF")
    )
    fig.update_xaxes(showgrid=False, linecolor="#E8EDF2")
    fig.update_yaxes(gridcolor="#EDF1F5", zeroline=False)
    return fig


def show_footer():
    st.markdown(
        """
        <div class="footer">
            <b>THERMORA</b> · Urban Heat Risk Prediction & Monitoring System
            <br>Academic Data Science Project · Historical data: 2021–2025
        </div>
        """,
        unsafe_allow_html=True
    )


def make_date_features(selected_date):
    month = selected_date.month
    day_of_year = selected_date.timetuple().tm_yday
    return {
        "Month_Sin": np.sin(2 * np.pi * month / 12),
        "Month_Cos": np.cos(2 * np.pi * month / 12),
        "Day_Sin": np.sin(2 * np.pi * day_of_year / 365.25),
        "Day_Cos": np.cos(2 * np.pi * day_of_year / 365.25)
    }


# ============================================================
# 5. SIDEBAR AND NAVIGATION
# ============================================================

def choose_workspace_page():
    st.session_state["active_navigation_group"] = "workspace"


def choose_information_page():
    st.session_state["active_navigation_group"] = "information"


if "active_navigation_group" not in st.session_state:
    st.session_state["active_navigation_group"] = "workspace"

with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-icon">T</div>
            <div>
                <div class="brand-name">THERMORA</div>
                <div class="brand-sub">URBAN HEAT INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("WORKSPACE")
    workspace_page = st.radio(
        "Workspace navigation",
        NAVIGATION["WORKSPACE"],
        key="workspace_navigation",
        label_visibility="collapsed",
        on_change=choose_workspace_page
    )

    st.markdown("---")
    st.caption("INFORMATION")
    information_page = st.radio(
        "Information navigation",
        NAVIGATION["INFORMATION"],
        key="information_navigation",
        label_visibility="collapsed",
        on_change=choose_information_page
    )

    page = (
        information_page
        if st.session_state["active_navigation_group"] == "information"
        else workspace_page
    )

    st.markdown("---")
    st.caption("PROJECT SNAPSHOT")
    st.markdown(
        f"""
        <div style="font-size:12px; line-height:1.9; color:#EAE5DA;">
        <b>Coverage</b> · 8 Pakistani cities<br>
        <b>Period</b> · 2021–2025<br>
        <b>Risk threshold</b> · 40°C<br>
        <b>Final model</b> · Logistic Regression
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.markdown(
        """
        <div style="font-size:11px;color:#C7D0D8;">
        <span style="color:#4C9976;">●</span> Model and dataset loaded
        <br><br>Academic Data Science Project
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 6. OVERVIEW DASHBOARD
# ============================================================

if page == "Overview Dashboard":
    page_header(
        "WORKSPACE / OVERVIEW",
        "Urban Heat Intelligence",
        "Monitor historical heat patterns and explore next-day heat-risk indicators across Pakistan."
    )

    total_records = len(df)
    total_cities = df["City"].nunique()
    high_risk_records = int(df["Heat_Risk"].sum())
    risk_share = high_risk_records / total_records * 100 if total_records else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Weather observations", f"{total_records:,}")
    k2.metric("Monitored cities", f"{total_cities}")
    k3.metric("High-risk observations", f"{high_risk_records:,}")
    k4.metric("High-risk share", f"{risk_share:.2f}%")

    st.markdown("")
    filter_col1, filter_col2, filter_col3 = st.columns([1.2, 1, 1])
    with filter_col1:
        selected_city = st.selectbox(
            "City filter",
            ["All cities"] + CITIES,
            key="overview_city"
        )
    with filter_col2:
        years = sorted(df["Date"].dt.year.dropna().unique().tolist())
        selected_year = st.selectbox("Year filter", ["All years"] + years, key="overview_year")
    with filter_col3:
        st.selectbox(
            "Risk threshold",
            [f"{HEAT_THRESHOLD}°C (project definition)"],
            disabled=True
        )

    filtered = df.copy()
    if selected_city != "All cities":
        filtered = filtered[filtered["City"] == selected_city]
    if selected_year != "All years":
        filtered = filtered[filtered["Date"].dt.year == selected_year]

    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        section_header(
            "Historical temperature trend",
            "Daily maximum temperature. The dashed line marks the project's 40°C threshold."
        )
        daily = (
            filtered.groupby("Date", as_index=False)["Temperature_Max"]
            .mean()
        )
        trend = px.line(
            daily,
            x="Date",
            y="Temperature_Max",
            labels={"Date": "Date", "Temperature_Max": "Maximum temperature (°C)"}
        )
        trend.update_traces(line=dict(color="#D99542", width=2))
        trend.add_hline(
            y=HEAT_THRESHOLD,
            line_dash="dash",
            line_color="#D66A55",
            annotation_text="40°C project threshold"
        )
        st.plotly_chart(style_chart(trend, 390), use_container_width=True)

        left, right = st.columns(2)

        with left:
            section_header("High-risk observations by city")
            by_city = (
                filtered.groupby("City", as_index=False)["Heat_Risk"]
                .sum()
                .sort_values("Heat_Risk", ascending=True)
            )
            city_fig = px.bar(
                by_city,
                x="Heat_Risk",
                y="City",
                orientation="h",
                labels={"Heat_Risk": "High-risk observations", "City": "City"}
            )
            city_fig.update_traces(marker_color="#D99542")
            st.plotly_chart(style_chart(city_fig, 350), use_container_width=True)

        with right:
            section_header("Heat-risk distribution")
            distribution = (
                filtered["Heat_Risk"]
                .map({0: "Normal", 1: "High risk"})
                .value_counts()
                .rename_axis("Risk category")
                .reset_index(name="Observations")
            )
            pie = px.pie(
                distribution,
                names="Risk category",
                values="Observations",
                hole=0.62,
                color="Risk category",
                color_discrete_map={"Normal": "#4C9976", "High risk": "#D66A55"}
            )
            st.plotly_chart(style_chart(pie, 350), use_container_width=True)

    st.markdown(
        '<div class="info-panel">Historical risk labels indicate whether the following day’s maximum temperature reached or exceeded 40°C. These are derived historical labels, not live weather observations.</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 7. HEAT RISK PREDICTION
# ============================================================

elif page == "Heat Risk Prediction":
    page_header(
        "WORKSPACE / PREDICTION",
        "Next-Day Heat Risk Prediction",
        "Enter weather conditions to estimate whether the following day's maximum temperature may reach 40°C."
    )

    st.markdown(
        '<div class="info-panel">Enter observations for one city and date. The trained model uses the same weather features and preprocessing pipeline used during model development.</div>',
        unsafe_allow_html=True
    )
    st.markdown("")

    with st.form("thermora_prediction_form"):
        st.markdown("**01 · Location and observation date**")
        top1, top2 = st.columns(2)
        with top1:
            city = st.selectbox("City", CITIES)
        with top2:
            prediction_date = st.date_input(
                "Observation date",
                value=date.today(),
                min_value=date(2000, 1, 1),
                max_value=date(2100, 12, 31)
            )

        st.markdown("---")
        st.markdown("**02 · Temperature conditions**")
        t1, t2, t3 = st.columns(3)
        with t1:
            temp_max = st.number_input(
                "Maximum temperature (°C)", -20.0, 60.0, 38.0, 0.5
            )
        with t2:
            temp_min = st.number_input(
                "Minimum temperature (°C)", -30.0, 50.0, 27.0, 0.5
            )
        with t3:
            temp_mean = st.number_input(
                "Mean temperature (°C)", -25.0, 55.0, 32.5, 0.5
            )

        st.markdown("---")
        st.markdown("**03 · Atmospheric conditions**")
        a1, a2, a3 = st.columns(3)
        with a1:
            humidity = st.number_input("Relative humidity (%)", 0.0, 100.0, 55.0, 1.0)
            dew_point = st.number_input("Dew point (°C)", -40.0, 45.0, 20.0, 0.5)
        with a2:
            wind_speed = st.number_input("Maximum wind speed", 0.0, 150.0, 12.0, 0.5)
            precipitation = st.number_input("Precipitation (mm)", 0.0, 500.0, 0.0, 0.5)
        with a3:
            cloud_cover = st.number_input("Cloud cover (%)", 0.0, 100.0, 25.0, 1.0)
            st.markdown(
                '<div class="small-muted" style="padding-top:8px;">Use the same units as the historical training dataset for every input.</div>',
                unsafe_allow_html=True
            )

        submitted = st.form_submit_button(
            "Generate heat-risk prediction",
            use_container_width=True
        )

    if submitted:
        errors = []

        if temp_min > temp_max:
            errors.append("Minimum temperature cannot be greater than maximum temperature.")
        if not temp_min <= temp_mean <= temp_max:
            errors.append("Mean temperature must be between minimum and maximum temperatures.")
        if dew_point > temp_mean:
            errors.append("Dew point should not exceed mean temperature.")
        if not all(np.isfinite(v) for v in [
            temp_max, temp_min, temp_mean, humidity, dew_point,
            wind_speed, precipitation, cloud_cover
        ]):
            errors.append("All weather inputs must be valid finite numbers.")

        if errors:
            for message in errors:
                st.error(message)
        else:
            date_features = make_date_features(prediction_date)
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
                **date_features
            }])[FEATURE_COLUMNS]

            try:
                prediction = int(model.predict(input_data)[0])
                probability = float(model.predict_proba(input_data)[0][1])

                st.markdown("---")
                section_header("Prediction result", f"{city} · Observation date: {prediction_date:%d %B %Y}")

                result_col, probability_col = st.columns([1, 1.2])
                with result_col:
                    if prediction == 1:
                        st.markdown(
                            """
                            <div class="result-card">
                                <div class="result-label">Model classification</div>
                                <div class="result-value risk-high">High heat risk</div>
                                <p class="small-muted">The model classifies the next day as reaching or exceeding the project's 40°C threshold.</p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            """
                            <div class="result-card">
                                <div class="result-label">Model classification</div>
                                <div class="result-value risk-normal">Normal day</div>
                                <p class="small-muted">The model classifies the next day as remaining below the project's 40°C threshold.</p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                with probability_col:
                    st.metric("Estimated high-risk probability", f"{probability * 100:.1f}%")
                    gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%", "font": {"color": "#1C3A50"}},
                        title={"text": "High-risk probability", "font": {"color": "#667787"}},
                        gauge={
                            "axis": {"range": [0, 100], "ticksuffix": "%"},
                            "bar": {"color": "#D99542"},
                            "bgcolor": "#FFFFFF",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 50], "color": "#E5EFE9"},
                                {"range": [50, 100], "color": "#F5E6E1"}
                            ]
                        }
                    ))
                    gauge.update_layout(
                        height=230,
                        margin=dict(l=20, r=20, t=45, b=10),
                        paper_bgcolor="rgba(0,0,0,0)"
                    )
                    st.plotly_chart(gauge, use_container_width=True)

                st.caption(
                    "This is a model-estimated probability, not a guaranteed weather forecast. "
                    "The model was trained on historical data from 2021–2025. Predictions "
                    "outside the training period or historical input ranges may be less reliable."
                )

            except Exception as error:
                st.error("The prediction could not be generated. Please check the model and input values.")
                with st.expander("Technical details"):
                    st.exception(error)


# ============================================================
# 8. CITY MONITORING
# ============================================================

elif page == "City Monitoring":
    page_header(
        "WORKSPACE / CITY MONITORING",
        "Explore City Conditions",
        "Compare historical temperature patterns and next-day heat-risk labels for each monitored city."
    )

    selected_city = st.selectbox("Select a city", CITIES, key="monitor_city")
    city_df = df[df["City"] == selected_city].copy()

    if city_df.empty:
        st.warning("No historical records are available for this city.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Observations", f"{len(city_df):,}")
        c2.metric("Average maximum temperature", f"{city_df['Temperature_Max'].mean():.1f} °C")
        c3.metric("Highest maximum temperature", f"{city_df['Temperature_Max'].max():.1f} °C")
        c4.metric("High-risk observations", f"{int(city_df['Heat_Risk'].sum()):,}")

        section_header("Temperature history", f"Daily maximum temperature for {selected_city}.")
        line = px.line(
            city_df,
            x="Date",
            y="Temperature_Max",
            labels={"Date": "Date", "Temperature_Max": "Maximum temperature (°C)"}
        )
        line.update_traces(line=dict(color="#D99542", width=2))
        line.add_hline(
            y=HEAT_THRESHOLD,
            line_dash="dash",
            line_color="#D66A55",
            annotation_text="40°C project threshold"
        )
        st.plotly_chart(style_chart(line, 390), use_container_width=True)

        left, right = st.columns(2)
        with left:
            section_header("Monthly temperature profile")
            monthly = (
                city_df.assign(Month=city_df["Date"].dt.month)
                .groupby("Month", as_index=False)["Temperature_Max"]
                .mean()
            )
            monthly_fig = px.bar(
                monthly,
                x="Month",
                y="Temperature_Max",
                labels={"Month": "Month number", "Temperature_Max": "Average maximum temperature (°C)"}
            )
            monthly_fig.update_traces(marker_color="#D99542")
            st.plotly_chart(style_chart(monthly_fig, 340), use_container_width=True)

        with right:
            section_header("Yearly high-risk observations")
            yearly = (
                city_df.assign(Year=city_df["Date"].dt.year)
                .groupby("Year", as_index=False)["Heat_Risk"]
                .sum()
            )
            yearly_fig = px.bar(
                yearly,
                x="Year",
                y="Heat_Risk",
                labels={"Year": "Year", "Heat_Risk": "High-risk observations"}
            )
            yearly_fig.update_traces(marker_color="#D66A55")
            st.plotly_chart(style_chart(yearly_fig, 340), use_container_width=True)

        section_header("Historical records", "Most recent observations are displayed first.")
        display_columns = [
            "Date", "Temperature_Max", "Temperature_Min",
            "Temperature_Mean", "Relative_Humidity", "Heat_Risk"
        ]
        table = city_df[display_columns].sort_values("Date", ascending=False).copy()
        table["Heat_Risk"] = table["Heat_Risk"].map({0: "Normal", 1: "High risk"})
        st.dataframe(table, use_container_width=True, hide_index=True)

        csv = city_df[display_columns].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download city data (CSV)",
            data=csv,
            file_name=f"thermora_{selected_city.lower()}_history.csv",
            mime="text/csv"
        )


# ============================================================
# 9. ANALYTICS AND INSIGHTS
# ============================================================

elif page == "Analytics & Insights":
    page_header(
        "WORKSPACE / ANALYTICS",
        "Analytics & Insights",
        "Explore seasonal patterns, city-level differences, and relationships among weather variables."
    )

    year_options = sorted(df["Date"].dt.year.dropna().unique().tolist())
    selected_year = st.selectbox("Select analysis year", ["All years"] + year_options)
    analysis_df = df.copy()
    if selected_year != "All years":
        analysis_df = analysis_df[analysis_df["Date"].dt.year == selected_year]

    if analysis_df.empty:
        st.warning("No observations are available for the selected year.")
    else:
        left, right = st.columns(2)

        with left:
            section_header("Monthly high-risk pattern")
            monthly_risk = (
                analysis_df.assign(Month=analysis_df["Date"].dt.month)
                .groupby("Month", as_index=False)["Heat_Risk"]
                .mean()
            )
            monthly_risk["Risk_Percentage"] = monthly_risk["Heat_Risk"] * 100
            risk_fig = px.bar(
                monthly_risk,
                x="Month",
                y="Risk_Percentage",
                labels={"Month": "Month", "Risk_Percentage": "High-risk observations (%)"}
            )
            risk_fig.update_traces(marker_color="#D66A55")
            st.plotly_chart(style_chart(risk_fig, 350), use_container_width=True)

        with right:
            section_header("Average maximum temperature by city")
            city_temp = (
                analysis_df.groupby("City", as_index=False)["Temperature_Max"]
                .mean()
                .sort_values("Temperature_Max", ascending=True)
            )
            temp_fig = px.bar(
                city_temp,
                x="Temperature_Max",
                y="City",
                orientation="h",
                labels={"Temperature_Max": "Average maximum temperature (°C)", "City": "City"}
            )
            temp_fig.update_traces(marker_color="#D99542")
            st.plotly_chart(style_chart(temp_fig, 350), use_container_width=True)

        section_header("Weather feature correlation", "Pearson correlation across numeric weather variables.")
        numeric_features = [
            "Temperature_Max", "Temperature_Min", "Temperature_Mean",
            "Relative_Humidity", "Dew_Point", "Wind_Speed_Max",
            "Precipitation", "Cloud_Cover", "Heat_Risk"
        ]
        correlation = analysis_df[numeric_features].corr(numeric_only=True)
        heatmap = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto"
        )
        st.plotly_chart(style_chart(heatmap, 510), use_container_width=True)

        section_header("City-level summary")
        summary = (
            analysis_df.groupby("City")
            .agg(
                Observations=("Heat_Risk", "size"),
                Average_Max_Temp=("Temperature_Max", "mean"),
                Highest_Max_Temp=("Temperature_Max", "max"),
                High_Risk_Observations=("Heat_Risk", "sum"),
                High_Risk_Rate=("Heat_Risk", "mean")
            )
            .reset_index()
        )
        summary["Average_Max_Temp"] = summary["Average_Max_Temp"].round(2)
        summary["Highest_Max_Temp"] = summary["Highest_Max_Temp"].round(2)
        summary["High_Risk_Rate"] = (summary["High_Risk_Rate"] * 100).round(2)
        summary = summary.rename(columns={"High_Risk_Rate": "High_Risk_Rate_Percent"})
        st.dataframe(summary, use_container_width=True, hide_index=True)


# ============================================================
# 10. DATA AND METHODOLOGY
# ============================================================

elif page == "Data & Methodology":
    page_header(
        "INFORMATION / METHODOLOGY",
        "Data & Methodology",
        "A transparent overview of the historical dataset, preparation process, model development, and evaluation."
    )

    section_header("Data sources")
    st.markdown(
        """
        - **Open-Meteo Historical Weather API:** Historical weather observations and meteorological variables.
        - **NASA POWER Daily API:** Historical meteorological data used during the project's data collection process.

        The project dataset covers 2021–2025 across eight Pakistani cities:
        Lahore, Islamabad, Karachi, Faisalabad, Multan, Peshawar, Quetta, and Hyderabad.
        """
    )

    section_header("Dataset overview")
    d1, d2, d3 = st.columns(3)
    d1.metric("Cities", "8")
    d2.metric("Historical period", "2021–2025")
    d3.metric("Model observations", f"{len(df):,}")

    st.markdown(
        """
        **Weather features used:** maximum, minimum and mean temperature, relative humidity,
        dew point, maximum wind speed, precipitation, cloud cover, city, and cyclical date features.

        **Target variable:** next-day maximum temperature reaching or exceeding 40°C.
        """
    )

    section_header("Data preparation and model development")
    steps = [
        ("01", "Data cleaning", "Date parsing, numeric conversion, validation, and removal of unusable records."),
        ("02", "Target creation", "Next-day maximum temperature is used to create the binary heat-risk target."),
        ("03", "Feature engineering", "Month and day-of-year are represented using cyclical sine and cosine features."),
        ("04", "Model comparison", "Logistic Regression, Random Forest, and Support Vector Machine were evaluated."),
        ("05", "Hyperparameter tuning", "GridSearchCV and five-fold chronological cross-validation were used in model development."),
        ("06", "Final model", "Tuned Logistic Regression was selected based on the comparative evaluation.")
    ]

    for number, heading, description in steps:
        st.markdown(
            f"""
            <div style="display:flex;gap:14px;padding:13px 0;border-bottom:1px solid #E5EAF0;">
                <div style="background:#EAE5DA;color:#BC7540;border-radius:9px;
                            min-width:37px;height:37px;display:flex;align-items:center;
                            justify-content:center;font-weight:800;">{number}</div>
                <div><b style="color:#1C3A50;">{heading}</b>
                <div style="font-size:13px;color:#667787;margin-top:3px;">{description}</div></div>
            </div>
            """,
            unsafe_allow_html=True
        )

    section_header("Final model test performance")
    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy", "Precision", "Recall",
            "F1-score", "PR-AUC", "Balanced accuracy"
        ],
        "Test result": [
            "94.71%", "63.43%", "95.75%",
            "76.31%", "92.13%", "95.18%"
        ]
    })
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="info-panel">The 40°C threshold is a project-defined classification criterion. It is not a universal medical threshold or an official heat-health warning standard.</div>',
        unsafe_allow_html=True
    )

    section_header("Model limitations")
    st.markdown(
        """
        1. High-risk observations form a minority of the dataset.
        2. Weather patterns and risk distributions differ across cities.
        3. Karachi and Quetta have limited high-risk examples in the test data.
        4. The model uses a limited set of weather variables and does not include every factor that affects heat exposure.
        5. Historical patterns may not represent unusual future weather conditions.
        6. The model predicts a next-day temperature threshold, not complete heatwave conditions or individual health impacts.
        7. Predictions depend on the accuracy and relevance of user-provided weather inputs.
        """
    )


# ============================================================
# 11. ABOUT THERMORA
# ============================================================

elif page == "About THERMORA":
    page_header(
        "INFORMATION / ABOUT",
        "About THERMORA",
        "An academic Data Science project focused on understanding and predicting urban heat risk."
    )

    st.markdown(
        """
        <div class="result-card">
            <div class="eyebrow">PROJECT OVERVIEW</div>
            <div style="font-size:23px;font-weight:800;color:#1C3A50;">
                Understand heat. Anticipate risk.
            </div>
            <p style="color:#667787;font-size:14px;line-height:1.8;">
                THERMORA is an urban heat-risk prediction and monitoring system designed
                to analyze historical weather patterns and estimate next-day high-temperature
                risk across eight major Pakistani cities.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_header("Project objectives")
    objectives = [
        "Analyze historical weather patterns across selected Pakistani cities.",
        "Prepare weather data for machine-learning analysis.",
        "Compare classification models and select a suitable final model.",
        "Estimate next-day high-temperature risk from weather inputs.",
        "Present historical patterns and model findings through interactive visualizations."
    ]
    for objective in objectives:
        st.markdown(f"- {objective}")

    section_header("Technology stack")
    tech1, tech2, tech3, tech4 = st.columns(4)
    tech1.metric("Language", "Python")
    tech2.metric("Frontend", "Streamlit")
    tech3.metric("ML", "Scikit-learn")
    tech4.metric("Charts", "Plotly")

    st.markdown(
        """
        **Other tools:** Pandas, NumPy, Joblib, VS Code, and GitHub.

        **Disclaimer:** THERMORA is an academic prediction prototype. It should not replace
        official weather forecasts, emergency alerts, or public-health guidance.
        """
    )


# ============================================================
# 12. FOOTER
# ============================================================

show_footer()
