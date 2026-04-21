from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

# -------------------------------------------------------
# Create the FastAPI application
# title, description, version → appear in the Swagger UI
# -------------------------------------------------------
app = FastAPI(
    title="🩺 Diabetes Risk Prediction API",
    description="""
## ML Model Deployed as a Web Service

This API takes 8 medical measurements of a patient and predicts 
whether they are at risk of diabetes.

### How it works:
1. Send patient data via POST request to `/predict`
2. The model normalizes the data (same way as training)
3. Random Forest (100 trees) votes on the prediction
4. You get: prediction + probability + medical note

> ⚠️ This is an educational demo, not a real medical diagnostic tool.
    """,
    version="1.0.0"
)

# Load model and scaler ONCE at startup
print(" Loading model and scaler...")
model  = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")
print(" Model ready!")


# PatientData: the input schema
class PatientData(BaseModel):
    Pregnancies: int = Field(..., ge=0, le=20,
        description="Number of pregnancies (0-20)")
    Glucose: float = Field(..., gt=0, le=300,
        description="Plasma glucose concentration (mg/dL)")
    BloodPressure: float = Field(..., gt=0, le=200,
        description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(..., ge=0, le=100,
        description="Triceps skin fold thickness (mm)")
    Insulin: float = Field(..., ge=0, le=900,
        description="2-Hour serum insulin (mu U/ml)")
    BMI: float = Field(..., gt=0, le=70,
        description="Body mass index (weight in kg / height in m²)")
    DiabetesPedigreeFunction: float = Field(..., gt=0, le=3,
        description="Diabetes pedigree function (family history score)")
    Age: int = Field(..., gt=0, le=120,
        description="Age in years")

    # Example values shown in Swagger UI automatically
    class Config:
        json_schema_extra = {
            "example": {
                "Pregnancies": 6,
                "Glucose": 148,
                "BloodPressure": 72,
                "SkinThickness": 35,
                "Insulin": 0,
                "BMI": 33.6,
                "DiabetesPedigreeFunction": 0.627,
                "Age": 50
            }
        }



@app.get("/")
def home():
    return {
        "message": "🩺 Diabetes Prediction API is running!",
        "docs": "Go to /docs to test the API visually",
        "endpoint": "POST /predict with patient data"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model": "Random Forest", "version": "1.0.0"}

@app.post("/predict")
def predict(data: PatientData):

    # Step A: Convert input to numpy array
    features = np.array([[
        data.Pregnancies,
        data.Glucose,
        data.BloodPressure,
        data.SkinThickness,
        data.Insulin,
        data.BMI,
        data.DiabetesPedigreeFunction,
        data.Age
    ]])

    # Step B: Normalize using the saved scaler
    features_scaled = scaler.transform(features)

    # Step C: Get prediction (0 or 1)
    prediction = model.predict(features_scaled)[0]

    # Step D: Get probability (how confident is the model?)
    probability = model.predict_proba(features_scaled)[0][1]

    # Step E: Determine risk level based on probability
    if probability < 0.3:
        risk_level = "🟢 Low Risk"
    elif probability < 0.6:
        risk_level = "🟡 Moderate Risk"
    else:
        risk_level = "🔴 High Risk"

    # Step F: Return clean JSON response
    return {
        "prediction": int(prediction),
        "result": "Diabetic" if prediction == 1 else "Not Diabetic",
        "probability_of_diabetes": round(float(probability), 3),
        "risk_level": risk_level,
        "patient_data_received": {
            "age": data.Age,
            "glucose": data.Glucose,
            "bmi": data.BMI
        },
        "disclaimer": "⚠️ Educational demo only — not a real medical diagnosis."
    }

# RUN THE SERVER
# WHY uvicorn?
#   → Uvicorn is the web server that makes FastAPI work
#   → host="0.0.0.0" = accept connections from any device
#     (not just your own PC — important for network access)
#   → port=8000 = the door number people connect through
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)