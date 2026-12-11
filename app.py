
# # ============================================
# # CUSTOMER CHURN PREDICTION API
# # FASTAPI + MLFLOW + SKLEARN PIPELINE
# # ============================================

# import mlflow
# import mlflow.sklearn
# import pandas as pd

# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from typing import Dict, Any


# # ============================================
# # 1. FASTAPI APPLICATION
# # ============================================

# app = FastAPI(
#     title="Customer Churn Prediction API",
#     description="MLflow Customer Churn Deployment",
#     version="4.0"
# )


# # ============================================
# # 2. MLFLOW CONFIGURATION
# # ============================================

# mlflow.set_tracking_uri(
#     "sqlite:///C:/mlflow_tracking/mlflow.db"
# )

# # IMPORTANT:
# # Replace this with the NEW RUN ID
# # created after logging the complete pipeline.

# RUN_ID = "8ec6501292124d8e9c83348875960ec5"

# MODEL_URI = f"runs:/{RUN_ID}/model"


# # ============================================
# # 3. CUSTOMER FEATURES
# # ============================================

# FEATURES = [
#     "Age",
#     "Gender",
#     "Tenure",
#     "Usage Frequency",
#     "Support Calls",
#     "Payment Delay",
#     "Subscription Type",
#     "Contract Length",
#     "Total Spend",
#     "Last Interaction"
# ]


# # ============================================
# # 4. LOAD COMPLETE PIPELINE
# # ============================================

# model = None
# model_error = None

# try:

#     model = mlflow.sklearn.load_model(MODEL_URI)

#     # Verify complete pipeline
#     if not hasattr(model, "named_steps"):
#         raise TypeError(
#             "Loaded model is not a complete sklearn Pipeline."
#         )

#     required_steps = {"preprocessing", "model"}

#     if not required_steps.issubset(set(model.named_steps.keys())):
#         raise TypeError(
#             "Pipeline must contain preprocessing and model steps."
#         )

#     print("Complete pipeline loaded successfully!")
#     print("Model type:", type(model))
#     print("Pipeline steps:", list(model.named_steps.keys()))

# except Exception as e:

#     model = None
#     model_error = str(e)

#     print("Model loading failed:", model_error)


# # ============================================
# # 5. INPUT SCHEMA
# # ============================================

# class CustomerData(BaseModel):
#     features: Dict[str, Any]


# # ============================================
# # 6. HOME ENDPOINT
# # ============================================

# @app.get("/")
# def home():

#     return {
#         "message": "Customer Churn API is running",
#         "version": "4.0"
#     }


# # ============================================
# # 7. HEALTH CHECK
# # ============================================

# @app.get("/health")
# def health():

#     return {
#         "status": "healthy",
#         "model_loaded": model is not None,
#         "model_error": model_error
#     }


# # ============================================
# # 8. MODEL INFORMATION
# # ============================================

# @app.get("/model-info")
# def model_info():

#     return {
#         "run_id": RUN_ID,
#         "model_uri": MODEL_URI,
#         "model_loaded": model is not None,
#         "features": FEATURES,
#         "total_features": len(FEATURES),
#         "pipeline_steps": (
#             list(model.named_steps.keys())
#             if model is not None
#             else None
#         )
#     }


# # ============================================
# # 9. PREDICTION ENDPOINT
# # ============================================

# @app.post("/predict")
# def predict(data: CustomerData):

#     if model is None:
#         raise HTTPException(
#             status_code=503,
#             detail=model_error or "Model is not loaded"
#         )

#     try:

#         input_features = data.features

#         # Check missing features
#         missing = [
#             col for col in FEATURES
#             if col not in input_features
#         ]

#         # Check extra features
#         extra = [
#             col for col in input_features
#             if col not in FEATURES
#         ]

#         if missing or extra:
#             raise HTTPException(
#                 status_code=400,
#                 detail={
#                     "missing_features": missing,
#                     "extra_features": extra
#                 }
#             )

#         # Create DataFrame with original values
#         input_data = pd.DataFrame(
#             [[input_features[col] for col in FEATURES]],
#             columns=FEATURES
#         )

#         # Complete pipeline handles:
#         # StandardScaler
#         # OrdinalEncoder
#         # OneHotEncoder
#         # BaggingClassifier

#         prediction = model.predict(input_data)[0]

#         probabilities = model.predict_proba(input_data)[0]

#         result = int(prediction)

#         # Find class 1 probability safely
#         classes = list(model.classes_)
#         churn_index = classes.index(1)

#         churn_probability = float(
#             probabilities[churn_index]
#         )

#         return {
#             "success": True,
#             "prediction": result,
#             "churn_status": (
#                 "Churn" if result == 1 else "No Churn"
#             ),
#             "churn_probability": churn_probability
#         }

#     except HTTPException:
#         raise

#     except Exception as e:

#         raise HTTPException(
#             status_code=400,
#             detail=str(e)
#         )



import uuid
import logging

import mlflow
import mlflow.sklearn
import pandas as pd

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Query
from pydantic import BaseModel, ConfigDict, Field
from typing import Dict, Any


# ============================================
# 1. LOGGING CONFIGURATION
# ============================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("customer-churn-api")


# ============================================
# 2. MLFLOW CONFIGURATION
# ============================================

TRACKING_URI = "sqlite:///C:/mlflow_tracking/mlflow.db"

RUN_ID = "8ec6501292124d8e9c83348875960ec5"

MODEL_URI = f"runs:/{RUN_ID}/model"

mlflow.set_tracking_uri(TRACKING_URI)


# ============================================
# 3. FEATURE CONFIGURATION
# ============================================

FEATURES = [
    "Age",
    "Gender",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Subscription Type",
    "Contract Length",
    "Total Spend",
    "Last Interaction"
]


# ============================================
# 4. GLOBAL MODEL VARIABLES
# ============================================

model = None
model_error = None


# ============================================
# 5. MODEL LOADING
# ============================================

def load_model():

    global model, model_error

    try:

        logger.info("Loading model from MLflow...")

        loaded_model = mlflow.sklearn.load_model(
            MODEL_URI
        )

        if not hasattr(loaded_model, "named_steps"):

            raise TypeError(
                "Loaded model is not a complete Pipeline."
            )

        required_steps = {
            "preprocessing",
            "model"
        }

        if not required_steps.issubset(
            set(loaded_model.named_steps.keys())
        ):

            raise TypeError(
                "Required pipeline steps are missing."
            )

        if not hasattr(loaded_model, "predict_proba"):

            raise TypeError(
                "Model does not support probability prediction."
            )

        if not hasattr(loaded_model, "classes_"):

            raise TypeError(
                "Model does not expose class labels."
            )

        model = loaded_model
        model_error = None

        logger.info("Model loaded successfully.")
        logger.info("Model type: %s", type(model).__name__)
        logger.info("Pipeline steps: %s", list(model.named_steps))
        logger.info("Model classes: %s", list(model.classes_))

    except Exception as e:

        model = None
        model_error = str(e)

        logger.exception("Model loading failed.")


# ============================================
# 6. APPLICATION LIFESPAN
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    load_model()

    yield

    logger.info("API shutting down.")


# ============================================
# 7. FASTAPI APPLICATION
# ============================================

app = FastAPI(

    title="Customer Churn Prediction API",

    description="MLflow based Customer Churn Prediction Service",

    version="5.0",

    lifespan=lifespan
)


# ============================================
# 8. REQUEST TRACKING
# ============================================

@app.middleware("http")
async def request_middleware(request: Request, call_next):

    request_id = str(uuid.uuid4())

    request.state.request_id = request_id

    logger.info(
        "Request: %s | Path: %s",
        request_id,
        request.url.path
    )

    response = await call_next(request)

    response.headers["X-Request-ID"] = request_id

    return response


# ============================================
# 9. INPUT VALIDATION
# ============================================

class CustomerData(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    features: Dict[str, Any]


# ============================================
# 10. MODEL AVAILABILITY
# ============================================

def check_model():

    if model is None:

        raise HTTPException(
            status_code=503,
            detail={
                "message": "Model unavailable",
                "reason": model_error
            }
        )


# ============================================
# 11. INPUT PREPROCESSING
# ============================================

def prepare_input(features):

    missing = [
        col for col in FEATURES
        if col not in features
    ]

    extra = [
        col for col in features
        if col not in FEATURES
    ]

    if missing or extra:

        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "extra_features": extra
            }
        )

    input_data = pd.DataFrame(
        [[features[col] for col in FEATURES]],
        columns=FEATURES
    )

    return input_data


# ============================================
# 12. PREDICTION ENGINE
# ============================================

def predict_customer(input_data, threshold):

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)

    # Find churn class without assuming its data type.
    # Supports integer 1 or string "1".

    churn_index = next(
        (
            i for i, label in enumerate(classes)
            if str(label) == "1"
        ),
        None
    )

    if churn_index is None:

        raise ValueError(
            f"Churn class 1 not found. Actual classes: {classes}"
        )

    churn_probability = float(
        probabilities[churn_index]
    )

    prediction = int(
        churn_probability >= threshold
    )

    return {

        "prediction": prediction,

        "churn_status": (
            "Churn" if prediction == 1
            else "No Churn"
        ),

        "churn_probability": round(
            churn_probability, 6
        ),

        "threshold": threshold

    }


# ============================================
# 13. HOME ENDPOINT
# ============================================

@app.get("/")
def home():

    return {

        "success": True,

        "message": "Customer Churn API is running",

        "version": "5.0",

        "documentation": "/docs"

    }


# ============================================
# 14. HEALTH CHECK
# ============================================

@app.get("/health")
def health():

    return {

        "status": (
            "healthy" if model is not None
            else "unhealthy"
        ),

        "model_loaded": model is not None,

        "model_error": model_error

    }


# ============================================
# 15. MODEL INFORMATION
# ============================================

@app.get("/model-info")
def model_info():

    return {

        "run_id": RUN_ID,

        "model_uri": MODEL_URI,

        "model_loaded": model is not None,

        "model_type": (
            type(model.named_steps["model"]).__name__
            if model is not None
            else None
        ),

        "pipeline_steps": (
            list(model.named_steps.keys())
            if model is not None
            else None
        ),

        "model_classes": (
            [str(c) for c in model.classes_]
            if model is not None
            else None
        ),

        "features": FEATURES,

        "total_features": len(FEATURES)

    }


# ============================================
# 16. SINGLE PREDICTION
# ============================================

@app.post("/predict")
def predict(

    data: CustomerData,

    request: Request,

    threshold: float = Query(
        default=0.50,
        ge=0.0,
        le=1.0
    )

):

    check_model()

    try:

        input_data = prepare_input(
            data.features
        )

        result = predict_customer(
            input_data,
            threshold
        )

        logger.info(
            "Prediction successful | Request ID: %s",
            request.state.request_id
        )

        return {

            "success": True,

            "request_id": request.state.request_id,

            "result": result

        }

    except HTTPException:

        raise

    except Exception as e:

        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error."
        )


# ============================================
# 17. RUN SERVER
# ============================================

# python -m uvicorn app:app --reload
