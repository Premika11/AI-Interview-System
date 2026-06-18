import csv
from datetime import datetime
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import cv2
import av
import numpy as np


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
csv_file = "data/emotion_data.csv"



st.set_page_config(
    page_title="AI Interview Emotion Analysis",
    page_icon="🎯"
)

st.title("🎯 AI Interview Emotion Analysis System")
if "voice_emotion" not in st.session_state:
    st.session_state.voice_emotion = "Not Detected"

if "face_emotion" not in st.session_state:
    st.session_state.face_emotion = "Not Detected"
if "latest_face_emotion" not in st.session_state:
    st.session_state.latest_face_emotion = "Not Detected"
if st.button("🆕 Start New Interview"):
    with open(csv_file,"w",newline="")as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp",
            "Emotion"
        ])
    st.success(
        "New Interview Started!"
    )


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]
model = Sequential([
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(48,48,1)
    ),

    MaxPooling2D(pool_size=(2,2)),

    Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(pool_size=(2,2)),

    Conv2D(
        128,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(pool_size=(2,2)),

    Flatten(),

    Dense(
        128,
        activation='relu'
    ),

    Dropout(0.5),

    Dense(
        7,
        activation='softmax'
    )
])



model.load_weights(
    "emotion_weights.weights.h5"
)


print("Model loaded successfully!")
class FaceDetector(VideoProcessorBase):

    def __init__(self):
        self.frame_count = 0
        self.last_emotion = "Neutral"
        self.last_confidence = 0

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face,
                (48, 48)
            )

            face = face.astype("float32") / 255.0

            face = np.expand_dims(
                face,
                axis=-1
            )

            face = np.expand_dims(
                face,
                axis=0
            )

            self.frame_count += 1

            if self.frame_count % 5 == 0:

                prediction = model.predict(
                    face,
                    verbose=0
                )

                emotion_index = np.argmax(
                    prediction
                )

                self.last_emotion = emotion_labels[
                    emotion_index
                ]
                
                timestamp = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                with open(
                    csv_file,
                    "a",
                    newline=""
                ) as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        timestamp,
                        self.last_emotion
                    ])
                
                

                self.last_confidence = (
                    prediction[0][emotion_index] * 100
                )

            emotion = self.last_emotion
            confidence = self.last_confidence

            cv2.rectangle(
                img,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                img,
                f"{emotion} ({confidence:.1f}%)",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


webrtc_streamer(
    key="emotion-detection",
    video_processor_factory=FaceDetector
)
if st.button("📊 Generate Emotion Summary"):
    import pandas as pd
    df = pd.read_csv(csv_file)
    emotion_counts = (
        df["Emotion"]
        .value_counts()
    )
    st.subheader("Emotion summary")
    st.dataframe(
        emotion_counts
    )
    happy = emotion_counts.get(
        "Happy",
        0
    )
    neutral = emotion_counts.get(
        "Neutral",
        0
    )
    total = emotion_counts.sum()
    confidence_score = (
        ((happy+neutral)/total)*100
        if total > 0 else 0
    )
    st.metric(
        "Interview confidence score",
        f"{confidence_score:.1f}%"
    )
    import matplotlib.pyplot as plt
    st.subheader("Emotion distribution")
    fig1,ax1 = plt.subplots()
    ax1.pie(
        emotion_counts,
        labels=emotion_counts.index,
        autopct="%1.1f%%"
    )
    st.pyplot(fig1)
    st.subheader("Emotion Frequency")
    fig2,ax2 = plt.subplots()
    ax2.bar(
        emotion_counts.index,
        emotion_counts.values
    )
    ax2.set_xlabel("Emotion")
    ax2.set_ylabel("Count")
    st.pyplot(fig2)
    st.subheader("🎙️ Voice Emotion Detection")

if st.button("Record Voice (3 sec)"):

    import sounddevice as sd
    from scipy.io.wavfile import write
    from voice_emotion import predict_voice_emotion

    fs = 44100
    duration = 3

    recording = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    write(
        "live_audio.wav",
        fs,
        recording
    )

    emotion = predict_voice_emotion(
        "live_audio.wav"
    )
    st.session_state.voice_emotion = emotion

    st.success(
        f"🎙️ Voice Emotion: {emotion}"
    )
import pandas as pd

try:
    df = pd.read_csv(csv_file)

    if len(df) > 0:
        latest_face_emotion = df["Emotion"].iloc[-1]
    else:
        latest_face_emotion = "Not Detected"

except:
    latest_face_emotion = "Not Detected"
st.subheader(
    "🧠 Combined Emotion Analysis"
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "📷 Face Emotion",
        latest_face_emotion
    )

with col2:
    st.metric(
        "🎙️ Voice Emotion",
        st.session_state.voice_emotion
    )
