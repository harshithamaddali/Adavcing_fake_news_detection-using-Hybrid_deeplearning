import os
from flask import Flask, render_template, request
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load CNN model and tokenizer
cnn_model = load_model(os.path.join(BASE_DIR, "cnn_model.h5"))
tokenizer = pickle.load(open(os.path.join(BASE_DIR, "tokenizer.pkl"), "rb"))

# CNN prediction
def predict_cnn(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=300)

    fake_prob = float(cnn_model.predict(padded, verbose=0)[0][0])
    real_prob = 1 - fake_prob  

    return real_prob

def predict_fasttext(text):
    text = text.lower()

    fake_words = [
        "breaking", "shocking", "miracle", "cure", "secret", "exposed",
        "instantly", "overnight", "100%", "guaranteed", "doctors hate",
        "you won't believe", "viral", "click here"
    ]

    score = 0
    for w in fake_words:
        if w in text:
            score += 1

    # convert score to probability
    if score == 0:
        return 0.2
    elif score == 1:
        return 0.4
    elif score == 2:
        return 0.6
    else:
        return 0.8


# Hybrid decision logic
def hybrid_predict(text):
    cnn = predict_cnn(text)
    ft = predict_fasttext(text)

    cnn_percent = cnn * 100
    ft_percent = ft * 100

    text_lower = text.lower()

    fake_keywords = [
        "breaking", "shocking", "miracle", "cure", "secret",
        "instantly", "overnight", "viral", "exposed", "100%"
    ]

    # Rule 1: If sensational words appear → mark as FAKE
    for word in fake_keywords:
        if word in text_lower:
            return {
                "final": "FAKE NEWS",
                "cnn_percent": round(cnn_percent, 2),
                "fasttext_percent": round(ft_percent, 2)
            }

    # Rule 2: Normal hybrid decision
    hybrid_score = (0.6 * cnn_percent) + (0.4 * ft_percent)

    final = "REAL NEWS" if hybrid_score >= 50 else "FAKE NEWS"

    return {
        "final": final,
        "cnn_percent": round(cnn_percent, 2),
        "fasttext_percent": round(ft_percent, 2)
    }



@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        news = request.form["news"]
        result = hybrid_predict(news)
    return render_template("index.html", result=result)

@app.route("/explain")
def explain():
    return render_template("explain.html")

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
