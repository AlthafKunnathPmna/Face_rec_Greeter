import cv2
import dlib
import numpy as np
import pickle
import threading
import queue
import os
import uuid
from gtts import gTTS
from playsound import playsound
from flask import Flask, render_template, Response, jsonify

app = Flask(__name__)

# ======================
# GLOBAL LANGUAGE
# ======================
CURRENT_LANGUAGE = "en"   # en / ar / ml

# ======================
# gTTS AUDIO QUEUE
# ======================
audio_queue = queue.Queue()

def audio_worker():
    while True:
        text, lang = audio_queue.get()
        try:
            filename = f"temp_{uuid.uuid4().hex}.mp3"
            tts = gTTS(text=text, lang=lang)
            tts.save(filename)
            playsound(filename)
            os.remove(filename)
        except Exception as e:
            print("TTS error:", e)
        audio_queue.task_done()

threading.Thread(target=audio_worker, daemon=True).start()

def speak(text, lang):
    audio_queue.put((text, lang))

# ======================
# GREETING GENERATOR
# ======================
def get_greeting(name, lang):
    if lang == "ar":
        return f"السلام عليكم {name}"
    elif lang == "ml":
        return f"അസ്സലാമു അലൈക്കും {name}"
    else:
        return f"Hello {name}"

# ======================
# LOAD DLIB MODELS
# ======================
detector = dlib.get_frontal_face_detector()
sp = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
facerec = dlib.face_recognition_model_v1(
    "dlib_face_recognition_resnet_model_v1.dat"
)

# ======================
# LOAD FACE DATABASE
# ======================
with open("face_db.pkl", "rb") as f:
    db = pickle.load(f)

def recognize_face(face_embedding):
    name = "Unknown"
    min_dist = 0.6
    for person, db_emb in db.items():
        dist = np.linalg.norm(face_embedding - db_emb)
        if dist < min_dist:
            min_dist = dist
            name = person
    return name

# ======================
# MULTI-PERSON TRACKING
# ======================
people = {}              # name -> {miss, greeted}
MISS_THRESHOLD = 25

# ======================
# CAMERA
# ======================
cap = cv2.VideoCapture(0)

def generate_frames():
    global CURRENT_LANGUAGE

    while True:
        success, frame = cap.read()
        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector(rgb, 0)
        seen = set()

        for face in faces:
            shape = sp(rgb, face)
            embedding = np.array(
                facerec.compute_face_descriptor(rgb, shape)
            )

            name = recognize_face(embedding)

            if name != "Unknown":
                seen.add(name)

                if name not in people:
                    people[name] = {"miss": 0, "greeted": False}

                people[name]["miss"] = 0

                if not people[name]["greeted"]:
                    greeting = get_greeting(name, CURRENT_LANGUAGE)
                    speak(greeting, CURRENT_LANGUAGE)
                    people[name]["greeted"] = True

        # Remove people who left
        for name in list(people.keys()):
            if name not in seen:
                people[name]["miss"] += 1
                if people[name]["miss"] >= MISS_THRESHOLD:
                    people.pop(name)

        _, buffer = cv2.imencode(".jpg", frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )

# ======================
# FLASK ROUTES
# ======================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/greetings")
def greetings():
    data = []
    for name in people.keys():
        data.append({
            "name": name,
            "greeting": get_greeting(name, CURRENT_LANGUAGE)
        })
    return jsonify(data)

@app.route("/set_language/<lang>")
def set_language(lang):
    global CURRENT_LANGUAGE

    if lang not in ["en", "ar", "ml"]:
        return jsonify({"status": "error"})

    CURRENT_LANGUAGE = lang
    return jsonify({
        "status": "success",
        "language": CURRENT_LANGUAGE
    })

# ======================
# RUN
# ======================
if __name__ == "__main__":
    app.run(debug=True)
