
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib

# Initialize API
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn using Machine Learning",
    version="1.0.0"
)

# Load trained model
model = joblib.load("best_churn_model.pkl")


# Customer input schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }


# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:
        # Convert input into DataFrame
        input_data = pd.DataFrame(
            [customer.model_dump()]
        )

        # Make prediction
        prediction = int(model.predict(input_data)[0])

        # Get churn probability
        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        return {
            "prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": round(probability, 4),
            "retention_probability": round(1 - probability, 4)
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
