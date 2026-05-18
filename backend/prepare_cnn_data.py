import pandas as pd

# Load datasets
fake = pd.read_csv("../dataset/Fake.csv")
real = pd.read_csv("../dataset/True.csv")

# Add labels
fake["label"] = 0   # Fake news
real["label"] = 1   # Real news

# Combine and shuffle
data = pd.concat([fake, real])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Keep only required columns
data = data[["text", "label"]]

print("Total samples:", len(data))

# Save CNN dataset
data.to_csv("../dataset/cnn_data.csv", index=False)

print("CNN dataset prepared successfully")
