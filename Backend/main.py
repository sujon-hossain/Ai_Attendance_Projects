from contextlib import asynccontextmanager
from datetime import datetime
import csv
import io
import os
import pickle

import cv2
import face_recognition
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

TOLERANCE = 0.6
ENCODINGS_FILE = "model/face_recognition_model.pkl"
ATTENDANCE_FILE = "attendance.csv"

ml_context = {"encodings": [], "class_names": []}


def mark_attendance(name: str):
    """Append attendance record once per name per day to attendance.csv."""
    today_str = datetime.now().strftime("%d/%m/%Y")
    file_exists = os.path.exists(ATTENDANCE_FILE)

    already_marked = False
    if file_exists:
        with open(ATTENDANCE_FILE, "r", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2 and row[0] == name and row[1] == today_str:
                    already_marked = True
                    break

    if not already_marked:
        now = datetime.now()
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Name", "Date", "Time"])
            writer.writerow([name, now.strftime("%d/%m/%Y"), now.strftime("%H:%M:%S")])


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.load(f)
        ml_context["encodings"] = data.get("encodings", [])
        ml_context["class_names"] = data.get("class_names", [])
        print(f"Loaded {len(ml_context['class_names'])} faces from {ENCODINGS_FILE}")
    else:
        print(f"[WARNING] {ENCODINGS_FILE} not found.")
    yield
    ml_context.clear()


app = FastAPI(title="AttendAI Backend", lifespan=lifespan)

# Enable CORS so your Netlify frontend can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with your Netlify URL after deploying
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def health_check():
    return {
        "status": "online",
        "loaded_faces": len(ml_context["class_names"]),
        "known_people": ml_context["class_names"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    if len(ml_context["encodings"]) == 0:
        raise HTTPException(
            status_code=500,
            detail=f"No face encodings loaded. Check {ENCODINGS_FILE}.",
        )

    image_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    img_np = np.array(pil_img)

    # Downscale image to speed up CPU detection inside Docker
    small_img = cv2.resize(img_np, (0, 0), fx=0.5, fy=0.5)
    face_locs = face_recognition.face_locations(small_img)
    face_encs = face_recognition.face_encodings(small_img, face_locs)

    if len(face_encs) == 0:
        return {"name": "No Face Detected", "confidence": 0.0}

    encode_face = face_encs[0]
    face_dis = face_recognition.face_distance(ml_context["encodings"], encode_face)
    match_index = int(np.argmin(face_dis))
    best_distance = float(face_dis[match_index])

    # Convert distance (lower = better match) into a 0.0 - 1.0 confidence score
    confidence = max(0.0, min(1.0, 1.0 - best_distance))

    if best_distance < TOLERANCE:
        name = ml_context["class_names"][match_index]
        mark_attendance(name)
    else:
        name = "Unknown"

    return {
        "name": name,
        "confidence": round(confidence, 4),
    }


@app.get("/attendance")
async def get_attendance():
    """Return all saved attendance records from attendance.csv."""
    if not os.path.exists(ATTENDANCE_FILE):
        return {"records": []}

    records = []
    with open(ATTENDANCE_FILE, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
    return {"records": records}