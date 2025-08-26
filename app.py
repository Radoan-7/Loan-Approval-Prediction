from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn

# Define input schema with human-readable categories
class InputData(BaseModel):
    Married: str           # "Yes" or "No"
    ApplicantIncome: float
    Education: str         # "Graduate" or "Not Graduate"
    LoanAmount: float
    CreditHistory: float   # 1.0 or 0.0

# Load scaler and trained model
scaler = joblib.load("Scaler.pkl")
model = joblib.load("model.pkl")

app = FastAPI(title="Loan Approval Prediction API")

# Helper function to encode categorical variables
def encode_input(data: InputData):
    married_map = {"Yes": 1, "No": 0}
    education_map = {"Graduate": 1, "Not Graduate": 0}

    married_encoded = married_map.get(data.Married)
    education_encoded = education_map.get(data.Education)

    if married_encoded is None:
        raise ValueError("Married must be 'Yes' or 'No'")
    if education_encoded is None:
        raise ValueError("Education must be 'Graduate' or 'Not Graduate'")

    return np.array([[
        married_encoded,
        data.ApplicantIncome,
        education_encoded,
        data.LoanAmount,
        data.CreditHistory
    ]])

@app.post("/predict/")
def predict(input_data: InputData):
    try:
        # Encode categorical inputs
        x_values = encode_input(input_data)
        
        # Scale inputs
        scaled_x_values = scaler.transform(x_values)
        
        # Make prediction
        prediction = model.predict(scaled_x_values)
        prediction = int(prediction[0])
        
        return {
            "prediction": prediction,
            "status": "Approved" if prediction == 1 else "Rejected"
        }
    except ValueError as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
