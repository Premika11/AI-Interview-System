import pickle
import librosa
import numpy as np

# Load Model
with open("voice_emotion_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load Encoder
with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=None
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    return np.mean(
        mfcc.T,
        axis=0
    )

def predict_voice_emotion(audio_file):

    features = extract_features(
        audio_file
    )

    features = features.reshape(
        1,
        -1
    )

    prediction = model.predict(
        features
    )

    emotion = encoder.inverse_transform(
        prediction
    )

    return emotion[0]