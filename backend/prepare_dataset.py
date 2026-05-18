import pandas as pd

# Read CSV files
fake = pd.read_csv("../dataset/Fake.csv")
real = pd.read_csv("../dataset/True.csv")

# Add labels
fake["label"] = "__label__fake"
real["label"] = "__label__real"

# Keep only text and label
fake = fake[["label", "text"]]
real = real[["label", "text"]]

# Combine datasets
data = pd.concat([fake, real])

# Shuffle data
data = data.sample(frac=1).reset_index(drop=True)

# Save in FastText format
with open("../dataset/fake_news_fasttext.txt", "w", encoding="utf-8") as f:
    for _, row in data.iterrows():
        text = str(row["text"]).replace("\n", " ")
        f.write(f"{row['label']} {text}\n")

print("Dataset converted successfully")
print("Total rows:", len(data))
