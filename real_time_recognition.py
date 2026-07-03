import cv2
import numpy as np
import pickle
from PIL import Image
from mtcnn import MTCNN
from keras_facenet import FaceNet

# Load FaceNet

print("Loading FaceNet...")

embedder = FaceNet()

print("FaceNet Loaded Successfully")

# Load Classifier

print("Loading Classifier...")

with open("Models/face_classifier.pkl", "rb") as f:
    classifier = pickle.load(f)

print("Classifier Loaded Successfully")

# Load Normalizer

with open("Models/normalizer.pkl", "rb") as f:
    normalizer = pickle.load(f)

print("Normalizer Loaded Successfully")

# Initialize MTCNN

detector = MTCNN()

print("MTCNN Loaded Successfully")

# Start Webcam

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("\nStarting Real-Time Face Recognition...")
print("Press Q to Exit")

# Recognition Loop

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Convert BGR -> RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect Faces
    faces = detector.detect_faces(rgb_frame)

    # Loop through faces
    for face in faces:

        x, y, w, h = face['box']

        # Prevent negative values
        x = max(0, x)
        y = max(0, y)

        # Crop face
        face_crop = rgb_frame[y:y+h, x:x+w]

        # Skip empty crop
        if face_crop.size == 0:
            continue

        try:

            # Resize face
            face_image = Image.fromarray(face_crop)
            face_image = face_image.resize((160, 160))

            # Convert to array
            face_array = np.asarray(face_image)

            # Expand dimensions
            face_array = np.expand_dims(face_array, axis=0)

            # Generate embedding
            embedding = embedder.embeddings(face_array)

            # Normalize embedding
            embedding = normalizer.transform(embedding)

            # Predict name
            person_name = classifier.predict(embedding)[0]

            # Predict probability
            probability = classifier.predict_proba(embedding)[0]

            confidence = np.max(probability)

            # Unknown person handling
            if confidence < 0.60:
                person_name = "Unknown"

            # Draw Rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Text
            text = person_name

            # Put Text
            cv2.putText(
                frame,
                text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        except Exception as e:

            print("Error:", e)

    # Show Frame
    cv2.imshow("Real-Time Face Recognition", frame)

    # Exit on Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup

cap.release()
cv2.destroyAllWindows()