import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd


#load the labels

labels = joblib.load('../models/target_labels.joblib')

#Load the Models

models = joblib.load('../models/ml_pipeline.joblib')

app = FastAPI(title="Customer Retention Prediction API", description="API for predicting customer retention using a trained machine learning model.")

class Input(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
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
    MonthlyCharges: float
    TotalCharges: float

@app.get('/health')
def healthcheck():
    return {"status": "API is running ok"}

@app.post('/predict')
def predict(payload: Input):
    Input_df = pd.DataFrame([payload.dict()])
    Input_df.columns = Input_df.columns.str.lower()
    prediction = models.predict(Input_df)[0]
    prediction_label = labels.inverse_transform([prediction])[0]
    return {"prediction": str(prediction_label)}





