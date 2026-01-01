from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained pipeline model
model = joblib.load("linear_svc_tfidf_model.pkl")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    complaint_text = request.form["complaint"]

    # Prediction
    prediction = model.predict([complaint_text])[0]

    return render_template(
        "result.html",
        complaint=complaint_text,
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)
