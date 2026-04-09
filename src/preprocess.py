import os
import pandas as pd
from tqdm import tqdm
from feature_engineering import extract_features

def load_dataset():
    DATA_PATH = "data/raw/MLEndSND_Public"
    CSV_PATH = "data/raw/MLEndSND_Audio_Attributes.csv"

    df = pd.read_csv(CSV_PATH)

    X = []
    y = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        # Get label
        label = row['Numeral']

        # ✅ Keep only digits (0–9)
        if label >= 10:
            continue

        # Fix filename (zero padding)
        filename = str(row['Public filename']).zfill(5) + ".wav"
        file_path = os.path.join(DATA_PATH, filename)

        # Skip if file doesn't exist
        if not os.path.exists(file_path):
            continue

        # Extract features
        features = extract_features(file_path)

        if features is not None:
            X.append(features)
            y.append(label)

    return X, y