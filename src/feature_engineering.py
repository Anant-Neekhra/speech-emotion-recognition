import librosa
import numpy as np

def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, duration=3)

        # MFCC (most important)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)

        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)

        # Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        mel_mean = np.mean(mel, axis=1)

        # Combine all features
        features = np.hstack([mfcc_mean, chroma_mean, mel_mean])

        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None