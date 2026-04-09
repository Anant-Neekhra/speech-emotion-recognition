import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/MLEndSND_Audio_Attributes.csv")

counts = df['Intonation'].value_counts()

counts.plot(kind='bar')

plt.title("Emotion Distribution")
plt.xlabel("Emotion")
plt.ylabel("Count")

plt.savefig("figures/emotion_distribution.png")
plt.close()