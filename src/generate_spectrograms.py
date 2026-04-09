import os
import pandas as pd
from tqdm import tqdm
from spectrogram import save_spectrogram

DATA_PATH = "data/raw/MLEndSND_Public"
CSV_PATH = "data/raw/MLEndSND_Audio_Attributes.csv"
OUTPUT_PATH = "data/spectrograms"

os.makedirs(OUTPUT_PATH, exist_ok=True)

df = pd.read_csv(CSV_PATH)

for _, row in tqdm(df.iterrows(), total=len(df)):
    label = row['Numeral']

    # Only digits 0–9
    if label >= 10:
        continue

    filename = str(row['Public filename']).zfill(5) + ".wav"
    file_path = os.path.join(DATA_PATH, filename)

    if not os.path.exists(file_path):
        continue

    label_folder = os.path.join(OUTPUT_PATH, str(label))
    os.makedirs(label_folder, exist_ok=True)

    save_path = os.path.join(label_folder, filename.replace(".wav", ".png"))

    save_spectrogram(file_path, save_path)