import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Features (all lowercase now)
FEATURES = ["duration", "credit_amount", "age", "installment_commitment", "housing", "job"]
TARGET = "class"   # adjust if target column differs

# Load dataset
df = pd.read_csv("credit_customers.csv")

# Clean column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

print("Available columns:", df.columns)

X = df[FEATURES].copy()
y = df[TARGET]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Separate categorical & numeric columns
categorical_features = ["housing", "job"]
numeric_features = ["duration", "credit_amount", "age", "installment_commitment"]

# Preprocessor: encode categoricals, passthrough numerics
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features),
    ]
)

# Build pipeline: preprocessing + model
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train
pipeline.fit(X_train, y_train)

# ✅ Save the pipeline (preprocessing + model together)
joblib.dump(pipeline, "credit_model.pkl")

print("✅ Model trained and saved as credit_model.pkl")











# Prediction function (for direct use)
#def predict_input(duration, credit_amount, age, existing_credit, housing,):
 #   input_data = pd.DataFrame([[duration, credit_amount, age, existing_credit, housing]],
  #                            columns=["duration", "credit_amount", "age", "existing_credits", "housing"])
   # prediction = model.predict(input_data)[0]
    #return "Good Customer" if prediction == 1 else "Bad Customer"
    #return prediction





