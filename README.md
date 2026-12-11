# Customer Churn Prediction

A machine learning project that predicts whether a customer is likely to leave a service.

The project includes model training, experiment tracking with MLflow, a FastAPI backend, and a Streamlit user interface.

## Features

- Data preprocessing and feature engineering
- Training and comparison of machine learning models
- Model evaluation using accuracy, precision, recall, and F1-score
- Experiment tracking with MLflow
- Churn prediction through a FastAPI API
- Interactive dashboard built with Streamlit

## Machine Learning Models

The project compares:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Bagging Classifier

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- MLflow
- FastAPI
- Streamlit

## MLflow

The project uses MLflow to track model experiments, evaluation metrics, and model artifacts.

Before running the API, configure the MLflow tracking URI and model run ID in `app.py` for your environment. The model artifacts must be accessible from that tracking location.

## Dataset Features

The model uses customer information such as:

- Age
- Gender
- Tenure
- Usage Frequency
- Support Calls
- Payment Delay
- Subscription Type
- Contract Length
- Total Spend
- Last Interaction

## Goal

The goal of this project is to identify customers who may churn and provide a prediction that can support customer-retention decisions.

## Future Improvements

- Docker deployment
- Automated testing
- Model monitoring


