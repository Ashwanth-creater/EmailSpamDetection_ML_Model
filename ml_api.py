from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    message = data["message"]

    vector = vectorizer.transform([message])
    prediction = model.predict(vector)[0]

    result = "Spam" if prediction == 1 else "Not Spam"

    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(port=5000)