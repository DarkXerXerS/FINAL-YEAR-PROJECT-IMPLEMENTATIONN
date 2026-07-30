import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from streamlit_option_menu import option_menu

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="KWASU Carbon Emission System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_dataset():
    return pd.read_csv(
        "kwasu_carbon_emission_dataset_15000.csv"
    )

df = load_dataset()

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load(
    "models/best_carbon_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

feature_names = joblib.load(
    "models/feature_names.pkl"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main {
    background-color:#f5f7fa;
}

.metric-card {
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.1);
}

h1,h2,h3 {
    color:#1B5E20;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/427/427735.png",
        width=120
    )

    selected = option_menu(
        menu_title="Navigation",
        options=[
            "Dashboard",
            "Prediction",
            "Analytics",
            "Recommendations",
            "About"
        ],
        icons=[
            "house",
            "cpu",
            "bar-chart",
            "leaf",
            "info-circle"
        ],
        default_index=0
    )

# =====================================================
# DASHBOARD
# =====================================================

if selected == "Dashboard":

    st.title(
        "🌍 KWASU Campus Carbon Emission Dashboard"
    )

    total_emission = int(
        df["Carbon_Emission"].sum()
    )

    avg_emission = int(
        df["Carbon_Emission"].mean()
    )

    max_emission = int(
        df["Carbon_Emission"].max()
    )

    min_emission = int(
        df["Carbon_Emission"].min()
    )

    col1,col2,col3,col4 = st.columns(4)

    col1.metric(
        "Total CO₂",
        f"{total_emission:,} kg"
    )

    col2.metric(
        "Average CO₂",
        f"{avg_emission:,} kg"
    )

    col3.metric(
        "Maximum",
        f"{max_emission:,} kg"
    )

    col4.metric(
        "Minimum",
        f"{min_emission:,} kg"
    )

    st.divider()

    fig = px.line(
        df.head(365),
        y="Carbon_Emission",
        title="Carbon Emission Trend"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# PREDICTION PAGE
# =====================================================

elif selected == "Prediction":

    st.title("🤖 Carbon Emission Prediction")

    c1,c2,c3 = st.columns(3)

    with c1:

        electricity = st.number_input(
            "Electricity Usage",
            4000,
            25000,
            10000
        )

        diesel = st.number_input(
            "Generator Diesel",
            50,
            2000,
            500
        )

        staff = st.number_input(
            "Staff Count",
            300,
            2500,
            1000
        )

        students = st.number_input(
            "Student Count",
            2000,
            18000,
            8000
        )

    with c2:

        vehicles = st.number_input(
            "Vehicle Count",
            100,
            1500,
            500
        )

        petrol = st.number_input(
            "Petrol Consumption",
            20,
            500,
            100
        )

        water = st.number_input(
            "Water Consumption",
            20000,
            300000,
            100000
        )

        waste = st.number_input(
            "Waste Generated",
            100,
            4000,
            1000
        )

    with c3:

        gas = st.number_input(
            "Cafeteria Gas",
            10,
            500,
            100
        )

        renewable = st.number_input(
            "Renewable Energy",
            0,
            5000,
            1000
        )

        temp = st.slider(
            "Temperature",
            24.0,
            38.0,
            30.0
        )

        humidity = st.slider(
            "Humidity",
            40.0,
            95.0,
            60.0
        )

        activity = st.slider(
            "Academic Activity",
            1,
            5,
            3
        )

    if st.button(
        "Predict Carbon Emission",
        use_container_width=True
    ):

        features = np.array([[
            electricity,
            diesel,
            staff,
            students,
            vehicles,
            petrol,
            water,
            waste,
            gas,
            renewable,
            temp,
            humidity,
            activity
        ]])

        prediction = model.predict(features)[0]

        st.success(
            f"Estimated Carbon Emission: "
            f"{prediction:,.2f} kg CO₂e"
        )

# =====================================================
# ANALYTICS PAGE
# =====================================================

elif selected == "Analytics":

    st.title("📊 Emission Analytics")

    fig1 = px.histogram(
        df,
        x="Carbon_Emission",
        nbins=40,
        title="Emission Distribution"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    corr = df.corr(numeric_only=True)

    fig2 = px.imshow(
        corr,
        text_auto=True,
        title="Feature Correlation Matrix"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

# =====================================================
# RECOMMENDATION PAGE
# =====================================================

elif selected == "Recommendations":

    st.title(
        "🌱 Sustainability Recommendations"
    )

    st.info("""
    Recommendations are generated based on
    major emission contributors.
    """)

    st.markdown("""
    ### Recommended Actions

    ✅ Increase solar panel deployment

    ✅ Replace diesel generators
    with hybrid alternatives

    ✅ Promote campus shuttle buses

    ✅ Implement waste recycling

    ✅ Replace fluorescent bulbs
    with LED systems

    ✅ Deploy smart energy meters

    ✅ Conduct carbon awareness campaigns

    ✅ Plant trees around campus
    """)

# =====================================================
# ABOUT PAGE
# =====================================================

elif selected == "About":

    st.title("ℹ About System")

    st.write("""
    This project estimates and predicts
    carbon footprint emissions generated
    within KWASU campus operations.

    Developed using:

    - Python
    - Streamlit
    - Machine Learning
    - Random Forest/XGBoost
    - Plotly Analytics

    Institution:
    Kwara State University (KWASU)

    Project:
    Campus Carbon Footprint Emission
    Estimation System Using Machine Learning
    """)