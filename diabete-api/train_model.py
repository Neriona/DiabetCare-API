
# STEP 1: Import the tools we need
import pandas as pd         
import numpy as np           
from sklearn.model_selection import train_test_split  
from sklearn.ensemble import RandomForestClassifier  
from sklearn.preprocessing import StandardScaler      # to normalize data
from sklearn.metrics import accuracy_score            
import joblib                # to save the model and scaler as files


# STEP 2: Load the dataset

# This is a famous public medical dataset about diabetes
# It has 768 female patients with 8 medical measurements each
print(" Loading diabetes dataset...")

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

data = pd.read_csv(url, header=None, names=columns)
print(f" Dataset loaded: {data.shape[0]} patients, {data.shape[1]} columns")

print("\n Preprocessing data...")

cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data[cols_with_zeros] = data[cols_with_zeros].replace(0, np.nan)  
data.fillna(data.median(), inplace=True)                          


X = data.drop('Outcome', axis=1)  
y = data['Outcome']                


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n Training set: {X_train.shape[0]} patients")
print(f" Testing set:  {X_test.shape[0]} patients")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn scaling from train data
X_test_scaled  = scaler.transform(X_test)        # apply same scaling to test data

print("\n Data normalized")

print("\n 🌲 Training Random Forest model (100 trees)...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# STEP 8: Evaluate the model
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f" Model accuracy: {accuracy:.2%}")


# STEP 9: Save the model AND the scaler 

joblib.dump(model,  "diabetes_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n Model saved as: diabetes_model.pkl")
print(" Scaler saved as: scaler.pkl")
print("\n Training complete! Ready to build the API.")