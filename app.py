
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Vehicle Efficiency Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# ==========================================
# LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(
        MODEL_DIR / "vehicle_efficiency_model.pkl"
    )

@st.cache_data
def load_metadata():
    with open(MODEL_DIR / "model_metadata.json") as file:
        return json.load(file)

@st.cache_data
def load_results(filename):
    return pd.read_csv(DATA_DIR / filename)

@st.cache_data
def load_vehicle_data():
    df = pd.read_csv(DATA_DIR / "vehicles_cleaned.csv")
    return df[
        df["Vehicle_Technology"] != "Plug-in Hybrid"
    ].copy()

model = load_model()
metadata = load_metadata()
metrics = metadata["evaluation_metrics"]

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("🚗 Vehicle Efficiency")

    st.caption("Automotive Machine Learning")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Overview",
            "🚘 Vehicle Prediction",
            "📊 Model Analytics",
            "⚡ EV Analysis",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.metric(
        "Training Records",
        f"{metadata['training_records']:,}"
    )

    st.caption("Historical dataset: 1984–2021")

    st.caption("Developed by Shiv Patel")

# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "🏠 Overview":

    st.title("Vehicle Efficiency Predictor")

    st.markdown(
        "### Automotive Intelligence Powered by Machine Learning"
    )

    st.write(
        "An end-to-end machine learning application for "
        "predicting and analyzing vehicle fuel efficiency."
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Training Records",
        f"{metadata['training_records']:,}",
        border=True
    )

    c2.metric(
        "Random Split R²",
        f"{metrics['random_split_r2']:.4f}",
        border=True
    )

    c3.metric(
        "Overall MAE",
        f"{metrics['random_split_mae']:.4f}",
        border=True
    )

    c4.metric(
        "Input Features",
        len(metadata["features"]),
        border=True
    )

    st.caption(
        "Performance metrics are from historical evaluation "
        "before final model retraining."
    )

    st.subheader("Project Overview")

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.markdown("### Machine Learning")
            st.write(
                "Optimized Random Forest with automated "
                "preprocessing and hyperparameter tuning."
            )

        with st.container(border=True):
            st.markdown("### Vehicle Prediction")
            st.write(
                "Interactive efficiency estimates based "
                "on historical vehicle specifications."
            )

    with right:
        with st.container(border=True):
            st.markdown("### Model Evaluation")
            st.write(
                "Random, chronological, and unseen-model "
                "generalization testing."
            )

        with st.container(border=True):
            st.markdown("### Electric Vehicle Analysis")
            st.write(
                "Dedicated evaluation of EV efficiency "
                "and prediction limitations."
            )

    st.subheader("Historical Vehicle Trends")

    vehicles = load_vehicle_data()

    annual_counts = vehicles.groupby("Year").size()

    st.line_chart(annual_counts)

    st.caption("Eligible vehicle records by model year.")

    with st.expander("Model Input Features"):

        cols = st.columns(3)

        for i, feature in enumerate(metadata["features"]):
            with cols[i % 3]:
                st.write(
                    "✓ " + feature.replace("_", " ")
                )

# ==========================================
# PAGE 2: VEHICLE PREDICTION
# ==========================================

elif page == "🚘 Vehicle Prediction":

    st.title("Vehicle Efficiency Prediction")

    st.write(
        "Select vehicle specifications to estimate "
        "combined fuel efficiency."
    )

    vehicles = load_vehicle_data()

    left, right = st.columns(2)

    with left:

        fuel_type = st.selectbox(
            "Fuel Type",
            sorted(vehicles["Fuel_Type"].unique())
        )

        available = vehicles[
            vehicles["Fuel_Type"] == fuel_type
        ]

        manufacturer = st.selectbox(
            "Manufacturer",
            sorted(available["Manufacturer"].unique())
        )

        available = available[
            available["Manufacturer"] == manufacturer
        ]

        year = st.selectbox(
            "Model Year",
            sorted(
                available["Year"].unique(),
                reverse=True
            )
        )

        available = available[
            available["Year"] == year
        ]

        vehicle_class = st.selectbox(
            "Vehicle Class",
            sorted(available["Vehicle_Class"].unique())
        )

        available = available[
            available["Vehicle_Class"] == vehicle_class
        ]

        technology = st.selectbox(
            "Vehicle Technology",
            sorted(
                available["Vehicle_Technology"].unique()
            )
        )

        available = available[
            available["Vehicle_Technology"] == technology
        ]

    with right:

        drivetrain = st.selectbox(
            "Drivetrain",
            sorted(available["Drivetrain"].unique())
        )

        available = available[
            available["Drivetrain"] == drivetrain
        ]

        transmission = st.selectbox(
            "Transmission",
            sorted(available["Transmission"].unique())
        )

        available = available[
            available["Transmission"] == transmission
        ]

        is_ev = fuel_type == "Electricity"

        if is_ev:

            engine_size = 0.0
            cylinders = 0

            st.info(
                "Electric vehicle selected. "
                "Engine displacement and cylinders are zero."
            )

        else:

            engine_options = sorted(
                available["Engine_Size"].dropna().unique()
            )

            if not engine_options:
                st.warning(
                    "Engine displacement data is unavailable."
                )
                st.stop()

            engine_size = st.selectbox(
                "Engine Size (Liters)",
                engine_options
            )

            available = available[
                available["Engine_Size"] == engine_size
            ]

            cylinder_options = sorted(
                available["Cylinders"].dropna().unique()
            )

            if not cylinder_options:
                st.warning(
                    "Cylinder data is unavailable."
                )
                st.stop()

            cylinders = st.selectbox(
                "Number of Cylinders",
                cylinder_options
            )

    st.caption(
        "Available specifications are filtered using "
        "historical vehicle configurations."
    )

    st.divider()

    if st.button(
        "Predict Vehicle Efficiency",
        type="primary",
        use_container_width=True
    ):

        input_data = pd.DataFrame([{
            "Year": year,
            "Manufacturer": manufacturer,
            "Engine_Size": engine_size,
            "Cylinders": cylinders,
            "Drivetrain": drivetrain,
            "Transmission": transmission,
            "Fuel_Type": fuel_type,
            "Vehicle_Class": vehicle_class,
            "Vehicle_Technology": technology
        }])

        input_data = input_data[metadata["features"]]

        prediction = model.predict(input_data)[0]

        unit = (
            "MPGe"
            if is_ev or fuel_type == "CNG"
            else "MPG"
        )

        st.subheader("Prediction Results")

        c1, c2 = st.columns(2)

        c1.metric(
            "Predicted Combined Efficiency",
            f"{prediction:.2f} {unit}",
            border=True
        )

        if is_ev:

            c2.metric(
                "Estimated Energy Consumption",
                f"{3370 / prediction:.2f} kWh/100 mi",
                border=True
            )

            st.warning(
                "EV predictions have higher uncertainty "
                "because of limited historical EV data."
            )

        else:

            c2.metric(
                "Historical Overall MAE",
                f"{metrics['random_split_mae']:.2f}",
                border=True
            )

        st.caption(
            "Model estimate, not an official EPA rating. "
            "Historical MAE is not an individual "
            "prediction confidence interval."
        )

        with st.expander("Selected Vehicle Specifications"):

            display_input = input_data.T
            display_input.columns = ["Value"]
            st.dataframe(display_input)

# ==========================================
# PAGE 3: MODEL ANALYTICS
# ==========================================

elif page == "📊 Model Analytics":

    st.title("Model Analytics Dashboard")

    comparison = load_results(
        "final_model_comparison.csv"
    )

    generalization = load_results(
        "generalization_results.csv"
    )

    importance = load_results(
        "feature_importance.csv"
    )

    predictions = load_results(
        "prediction_results.csv"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Model Comparison",
        "Generalization",
        "Feature Importance",
        "Prediction Errors"
    ])

    with tab1:

        st.subheader("Machine Learning Model Comparison")

        st.dataframe(
            comparison.round(4),
            hide_index=True
        )

        c1, c2 = st.columns(2)

        with c1:

            st.write("**R² Score**")

            st.bar_chart(
                comparison.set_index("Model")["R2"]
            )

        with c2:

            st.write("**Prediction Errors**")

            st.bar_chart(
                comparison.set_index("Model")[
                    ["MAE", "RMSE"]
                ]
            )

        st.success(
            "The optimized Random Forest achieved "
            "the lowest overall test MAE."
        )

    with tab2:

        st.subheader("Generalization Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Random Split R²",
            f"{metrics['random_split_r2']:.4f}"
        )

        c2.metric(
            "Chronological R²",
            f"{metrics['chronological_r2']:.4f}"
        )

        c3.metric(
            "Unseen Model R²",
            f"{metrics['unseen_model_r2']:.4f}"
        )

        st.dataframe(
            generalization.round(4),
            hide_index=True
        )

        st.bar_chart(
            generalization.set_index("Evaluation")[
                ["MAE", "RMSE"]
            ]
        )

        st.info(
            "Prediction errors increase when evaluating "
            "newer or previously unseen vehicle models."
        )

        st.caption(
            "These are historical robustness checks, "
            "not independent external validation."
        )

    with tab3:

        st.subheader("Permutation Feature Importance")

        st.bar_chart(
            importance.set_index("Feature")["Importance"],
            horizontal=True
        )

        st.dataframe(
            importance.round(4),
            hide_index=True
        )

        st.caption(
            "Feature importance measures predictive "
            "contribution, not causation."
        )

    with tab4:

        st.subheader("Prediction Error Analysis")

        selected_fuel = st.selectbox(
            "Filter by Fuel Type",
            ["All"] + sorted(
                predictions["Fuel_Type"].unique()
            )
        )

        filtered = predictions.copy()

        if selected_fuel != "All":

            filtered = filtered[
                filtered["Fuel_Type"] == selected_fuel
            ]

        c1, c2 = st.columns(2)

        c1.metric(
            "Test Records",
            f"{len(filtered):,}"
        )

        c2.metric(
            "Mean Absolute Error",
            f"{filtered['Absolute_Error'].mean():.4f}"
        )

        st.scatter_chart(
            filtered,
            x="Actual",
            y="Predicted"
        )

        st.subheader("Largest Prediction Errors")

        st.dataframe(
            filtered.nlargest(10, "Absolute_Error"),
            hide_index=True
        )

# ==========================================
# PAGE 4: ELECTRIC VEHICLE ANALYSIS
# ==========================================

elif page == "⚡ EV Analysis":

    st.title("Electric Vehicle Efficiency Analysis")

    st.write(
        "Explore historical electric vehicle efficiency "
        "and machine learning performance."
    )

    vehicles = load_vehicle_data()

    ev = vehicles[
        vehicles["Fuel_Type"] == "Electricity"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Historical EV Records",
        len(ev),
        border=True
    )

    c2.metric(
        "EV Random Split MAE",
        f"{metrics['ev_mae']:.2f} MPGe",
        border=True
    )

    c3.metric(
        "Newer EV MAE",
        "9.24 MPGe",
        border=True
    )

    st.subheader("Average EV Efficiency by Model Year")

    yearly_ev = ev.groupby("Year")[
        "Combined_Efficiency"
    ].mean()

    st.line_chart(yearly_ev)

    st.subheader("EV Model Performance")

    ev_performance = pd.DataFrame({
        "Evaluation": [
            "Random Split",
            "Chronological Split"
        ],
        "MAE": [5.8131, 9.2392],
        "RMSE": [10.0265, 14.0436],
        "R2": [0.4874, 0.2749]
    })

    st.dataframe(
        ev_performance,
        hide_index=True
    )

    st.bar_chart(
        ev_performance.set_index("Evaluation")[
            ["MAE", "RMSE"]
        ]
    )

    st.subheader("EV Feature Importance")

    ev_importance = load_results(
        "ev_feature_importance.csv"
    )

    st.bar_chart(
        ev_importance.set_index("Feature")["Importance"],
        horizontal=True
    )

    st.subheader("Actual vs Predicted EV Efficiency")

    predictions = load_results(
        "prediction_results.csv"
    )

    ev_predictions = predictions[
        predictions["Fuel_Type"] == "Electricity"
    ]

    st.scatter_chart(
        ev_predictions,
        x="Actual",
        y="Predicted"
    )

    st.warning(
        "EV predictions are less reliable than overall "
        "predictions. Battery capacity, motor power, "
        "vehicle weight, and aerodynamic characteristics "
        "are not included in the model."
    )

# ==========================================
# PAGE 5: ABOUT PROJECT
# ==========================================

elif page == "ℹ️ About Project":

    st.title("About the Project")

    st.markdown("""
    ## Vehicle Fuel Efficiency Prediction

    This project demonstrates an end-to-end machine
    learning workflow for automotive efficiency analysis.

    ### Technologies Used

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Matplotlib and Seaborn
    - Jupyter Notebook
    - Streamlit
    - Joblib

    ### Machine Learning Models

    - Linear Regression
    - Random Forest Regressor
    - Gradient Boosting Regressor
    - Hyperparameter-optimized Random Forest

    ### Methodology

    1. Data collection and preprocessing
    2. Exploratory data analysis
    3. Machine learning model training
    4. Cross-validation
    5. Hyperparameter optimization
    6. Permutation feature importance
    7. Prediction error analysis
    8. Generalization testing
    9. Model deployment

    ### Dataset

    Historical vehicle fuel economy records originally
    sourced from FuelEconomy.gov.

    Dataset coverage: 1984–2021.

    ### Limitations

    - Limited electric vehicle training records.
    - Plug-in hybrid vehicles are excluded.
    - Battery and motor specifications are unavailable.
    - Predictions are restricted to historical configurations.
    - Historical evaluation is not independent external
      validation.
    - Overall error metrics combine MPG and MPGe targets.
    - Predictions are not official EPA ratings.

    ### Developer

    Shiv Patel
    """)

    st.markdown(
        "[Dataset Repository]"
        "(https://github.com/ajhenry/searchable-car-database)"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Vehicle Efficiency Prediction | "
    "Python • Scikit-learn • Streamlit"
)
