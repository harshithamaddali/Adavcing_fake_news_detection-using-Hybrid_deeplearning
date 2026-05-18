import fasttext
from sklearn.metrics import accuracy_score

# ----------------------------
# 1. File paths
# ----------------------------
TRAIN_FILE = "../dataset/fake_news_fasttext.txt"
MODEL_PATH = "fasttext_model"

# ----------------------------
# 2. Train FastText (3 epochs)
# ----------------------------
print("Training FastText model (3 epochs)...")

model = fasttext.train_supervised(
    input=TRAIN_FILE,
    epoch=3,              
    lr=0.5,
    wordNgrams=2,
    dim=100,
    loss="softmax",
    verbose=2
)

# ----------------------------
# 3. Save model
# ----------------------------
model.save_model(MODEL_PATH + ".bin")
print("FastText model saved successfully")

# ----------------------------
# 4. Evaluate accuracy
# ----------------------------
labels = []
preds = []

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    for line in f:
        label, text = line.split(" ", 1)
        pred = model.predict(text.strip())[0][0]

        labels.append(label.replace("__label__", ""))
        preds.append(pred.replace("__label__", ""))

accuracy = accuracy_score(labels, preds)
print(f"\nFastText Accuracy: {accuracy:.4f}")
