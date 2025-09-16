

from flask import Flask, render_template, request
import joblib
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = joblib.load("credit_model.pkl")

# Define features
FEATURES = [
    "duration", "credit_amount", "installment_commitment", "age",
     "housing", "existing_credits", "job",
    
]

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        try:
            # Collect form data
            data = {feature: [request.form[feature]] for feature in FEATURES}

            # Convert to DataFrame
            df_input = pd.DataFrame(data)

            # Predict
            prediction = model.predict(df_input)[0]

            # ✅ Change output style
            if prediction == "good":
                result = "✅ Good Customer"
            else:
                result = "❌ Bad Customer"

        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template("index.html", result=result)
    return prediction

if __name__ == "__main__":
    app.run(debug=True)












