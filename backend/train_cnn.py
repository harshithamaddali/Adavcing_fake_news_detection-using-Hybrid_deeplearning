import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
from tensorflow.keras.callbacks import EarlyStopping


# ===== DATA PATH =====
DATA_PATH = r"C:\Users\harsh\fake news detection\dataset\cnn_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

data = pd.read_csv(DATA_PATH)

# Ensure correct columns
texts = data["text"].astype(str).tolist()
labels = data["label"].values

print("Total samples:", len(texts))


# ===== TOKENIZATION =====
tokenizer = Tokenizer(num_words=20000)
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)
X = pad_sequences(sequences, maxlen=300)
y = np.array(labels)


# ===== SPLIT =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ===== CNN MODEL =====
model = Sequential([
    Embedding(20000, 128, input_length=300),
    Conv1D(128, 5, activation="relu"),
    GlobalMaxPooling1D(),
    Dense(64, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()


# ===== TRAIN (3 EPOCHS) =====
model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=3,
    batch_size=64,
    callbacks=[EarlyStopping(patience=1)]
)


# ===== EVALUATE =====
loss, accuracy = model.evaluate(X_test, y_test)
print(f"CNN Accuracy: {accuracy:.4f}")

import pickle

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Tokenizer saved successfully")

