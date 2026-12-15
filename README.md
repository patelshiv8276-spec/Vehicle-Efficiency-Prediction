
# Vehicle Fuel Efficiency Prediction Using Machine Learning

An end-to-end machine learning project for predicting
vehicle fuel efficiency and analyzing automotive
performance using historical vehicle specifications.

## Live Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vehicle-efficiency-prediction-sp.streamlit.app/)

[Launch Vehicle Efficiency Prediction App](https://vehicle-efficiency-prediction-sp.streamlit.app/)

## Project Overview

This project combines data analysis, machine learning,
model optimization, and interactive web application
development to estimate vehicle fuel efficiency.

The application supports conventional, hybrid, and
electric vehicle configurations from historical data.

## Key Features

- Analysis of 42,774 original vehicle records
- 41,016 eligible model training records
- Historical vehicle data from 1984–2021
- Nine vehicle specification input features
- Three machine learning algorithms
- Five-fold cross-validation
- Hyperparameter optimization
- Permutation feature importance
- Prediction error analysis
- Chronological and unseen-model evaluation
- Interactive five-page Streamlit application
- Dedicated electric vehicle analysis

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python 3.14 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Development | VS Code, Jupyter Notebook |

## Dataset

The dataset contains historical vehicle fuel economy
information originally sourced from FuelEconomy.gov.

- Original records: 42,774
- Cleaned records: 41,212
- Eligible modeling records: 41,016
- Historical coverage: 1984–2021
- Electric vehicle records: 241

### Dataset Sources

- [FuelEconomy.gov](https://www.fueleconomy.gov/)
- [Searchable Car Database](https://github.com/ajhenry/searchable-car-database)

## Machine Learning Methodology

1. Data collection and preprocessing
2. Exploratory data analysis
3. Feature selection and encoding
4. Machine learning model training
5. Five-fold cross-validation
6. Randomized hyperparameter optimization
7. Feature importance analysis
8. Prediction error analysis
9. Generalization testing
10. Model deployment using Streamlit

## Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.5180 | 2.3153 | 0.9218 |
| Random Forest | 0.7144 | 1.2508 | 0.9772 |
| Gradient Boosting | 1.1532 | 1.7039 | 0.9576 |
| Optimized Random Forest | 0.6902 | 1.2330 | 0.9778 |

The optimized Random Forest achieved the lowest
overall prediction error among the evaluated models.

Compared with Linear Regression, the optimized model
reduced random-split mean absolute error by 54.53%.

## Generalization Testing

| Evaluation | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Split | 0.6902 | 1.2330 | 0.9778 |
| Chronological Split | 1.3496 | 2.7693 | 0.9606 |
| Unseen Vehicle Models | 1.0297 | 1.7090 | 0.9551 |

These results demonstrate promising historical
generalization performance. However, they do not
constitute independent external validation.

## Electric Vehicle Analysis

| Evaluation | MAE (MPGe) | RMSE (MPGe) | R² |
|---|---:|---:|---:|
| Random Split | 5.8131 | 10.0265 | 0.4874 |
| Chronological Split | 9.2392 | 14.0436 | 0.2749 |

Electric vehicle predictions remain more challenging
because of limited historical EV records and missing
battery and motor specifications.

## Streamlit Application

The application includes five interactive pages:

1. Overview
2. Vehicle Prediction
3. Model Analytics
4. Electric Vehicle Analysis
5. About Project

Vehicle inputs are dynamically filtered to match
historical vehicle configurations.


## Application Screenshots

### Overview
![Overview](screenshots/overview.png)

### Vehicle Efficiency Prediction
![Vehicle Prediction](screenshots/vehicle_prediction.png)

### Model Analytics
![Model Analytics](screenshots/model_analytics.png)

### Electric Vehicle Analysis
![EV Analysis](screenshots/ev_analysis.png)

## Project Structure

    Vehicle_Efficiency_Prediction/
    ├── data/
    │   ├── vehicles.csv
    │   ├── vehicles_cleaned.csv
    │   ├── model_comparison.csv
    │   ├── cross_validation_results.csv
    │   ├── final_model_comparison.csv
    │   ├── feature_importance.csv
    │   ├── ev_feature_importance.csv
    │   ├── prediction_results.csv
    │   └── generalization_results.csv
    ├── models/
    │   ├── vehicle_efficiency_model.pkl
    │   └── model_metadata.json
    ├── notebooks/
    │   ├── 01_data_exploration.ipynb
    │   └── 02_model_training.ipynb
    ├── app.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation and Usage

Install the required dependencies:

    python -m pip install -r requirements.txt

Run the Streamlit application:

    python -m streamlit run app.py

For Windows users with the Python launcher:

    py -m streamlit run app.py

Open the application at:

    http://localhost:8501

## Limitations

- Historical data covers 1984–2021 only.
- Electric vehicles are underrepresented.
- Plug-in hybrid vehicles are excluded.
- Battery capacity, motor power, vehicle weight,
  and aerodynamic specifications are unavailable.
- Overall error metrics combine MPG and MPGe targets.
- Predictions are restricted to historical configurations.
- Hyperparameter selection and robustness evaluations
  are not fully independent.
- Predictions are estimates, not official EPA ratings.
- Saved model files should only be loaded from trusted sources.

## Future Improvements

- Incorporate newer vehicle datasets.
- Include additional electric vehicle specifications.
- Develop a dedicated EV prediction model.
- Improve prediction uncertainty estimation.
- Perform independent external validation.
- Explore additional machine learning algorithms.

## Author

Shiv Patel

## Acknowledgments

- U.S. Department of Energy
- U.S. Environmental Protection Agency
- FuelEconomy.gov
- AJHenry Searchable Car Database

AI-assisted development was used for code generation,
debugging, documentation, and interface design.


## License

The original project code is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Third-party vehicle datasets are subject to their original
licensing and redistribution terms.

Data sources:
- https://www.fueleconomy.gov/
- https://github.com/ajhenry/searchable-car-database

