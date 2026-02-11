from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model & vectorizer
model = joblib.load("../models/svm_model.pkl")
vectorizer = joblib.load("../models/tfidf_vectorizer.pkl")

label_map = {
    "Normal": "Normal",
    "Depression": "Depression",
    "Anxiety": "Anxiety",
    "Stress": "Stress"
}

@app.route("/", methods=["GET", "POST"])
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    user_text = ""

    if request.method == "POST":
        user_text = request.form["text"]
        text = user_text.lower()
        vec = vectorizer.transform([text])
        prediction = model.predict(vec)[0]

    return render_template(
        "index.html",
        prediction=prediction,
        user_text=user_text
    )

if __name__ == "__main__":
    app.run(debug=True)
