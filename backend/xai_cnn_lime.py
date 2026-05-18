import os
import numpy as np
import tensorflow as tf
import pickle
from lime.lime_text import LimeTextExplainer
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("🔹 Starting LIME explanation script...")

# -------------------------------
# Ensure static folder exists
# -------------------------------
if not os.path.exists("static"):
    os.makedirs("static")
    print("📁 static/ folder created")

# -------------------------------
# Load CNN model
# -------------------------------
print("🔹 Loading CNN model...")
model = tf.keras.models.load_model("cnn_model.h5")
print("✅ CNN model loaded")

# -------------------------------
# Load tokenizer
# -------------------------------
print("🔹 Loading tokenizer...")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)
print("✅ Tokenizer loaded")

MAX_LEN = 300
class_names = ["Fake", "Real"]

# -------------------------------
# Prediction function for LIME
# -------------------------------
def predict_proba(texts):
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=MAX_LEN)
    preds = model.predict(padded)
    return np.hstack((1 - preds, preds))

# -------------------------------
# LIME explanation
# -------------------------------
print("🔹 Creating LIME explainer...")
explainer = LimeTextExplainer(class_names=class_names)

sample_text = (
    "Breaking: Scientists confirm that drinking salt water every morning "
    "can cure all diseases instantly, shocking the medical community."
)

print("🔹 Generating explanation...")
exp = explainer.explain_instance(
    sample_text,
    predict_proba,
    num_features=10
)

# -------------------------------
# Save explanation
# -------------------------------
output_path = "static/lime.html"
exp.save_to_file(output_path)

print("✅ LIME explanation saved successfully!")
print(f"📄 File location: {output_path}")

