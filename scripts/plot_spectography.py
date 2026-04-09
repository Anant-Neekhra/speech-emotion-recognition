import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

file = "data/raw/MLEndSND_Public/00001.wav"

y, sr = librosa.load(file)

spec = librosa.feature.melspectrogram(y=y, sr=sr)
spec_db = librosa.power_to_db(spec, ref=np.max)

plt.figure(figsize=(8, 4))
librosa.display.specshow(spec_db, sr=sr)
plt.colorbar(format='%+2.0f dB')
plt.title("Mel Spectrogram")
plt.tight_layout()

# ✅ SAVE IMAGE
plt.savefig("figures/spectrogram.png")
plt.close()