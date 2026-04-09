import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

def save_spectrogram(file_path, save_path):
    try:
        y, sr = librosa.load(file_path, duration=3)

        spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
        spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

        plt.figure(figsize=(3,3))
        librosa.display.specshow(spectrogram_db, sr=sr)
        plt.axis('off')

        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()

    except Exception as e:
        print(f"Error processing {file_path}: {e}")