import os
import cv2
import numpy as np
from PIL import Image
from mtcnn import MTCNN

# Paths

INPUT_FOLDER = "Images"
OUTPUT_FOLDER = "Dataset"

# Create Dataset folder if not exists
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load MTCNN Model

print("Loading MTCNN model...")
detector = MTCNN()
print("MTCNN Loaded Successfully")

# Allowed image extensions

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

# Face Extraction Function

def extract_faces():

    # Loop through each person folder
    for person_name in os.listdir(INPUT_FOLDER):

        person_path = os.path.join(INPUT_FOLDER, person_name)

        # Skip if not folder
        if not os.path.isdir(person_path):
            continue

        print(f"\nProcessing Person: {person_name}")

        # Create output folder for person
        save_path = os.path.join(OUTPUT_FOLDER, person_name)
        os.makedirs(save_path, exist_ok=True)

        # Loop through images
        for img_file in os.listdir(person_path):

            # Skip non-images
            if not img_file.endswith(VALID_EXTENSIONS):
                continue

            img_path = os.path.join(person_path, img_file)

            print(f"Reading Image: {img_file}")

            # Read image
            image = cv2.imread(img_path)

            # Skip unreadable images
            if image is None:
                print("Could not read image")
                continue

            # Convert BGR → RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Detect faces
            faces = detector.detect_faces(image_rgb)

            # If no face found
            if len(faces) == 0:
                print("No face detected")
                continue

            # Loop through detected faces
            for i, face in enumerate(faces):

                x, y, w, h = face['box']

                # Prevent negative values
                x = max(0, x)
                y = max(0, y)

                # Crop face
                face_crop = image_rgb[y:y+h, x:x+w]

                # Skip empty crop
                if face_crop.size == 0:
                    print("Empty crop skipped")
                    continue

                # Resize face to 160x160
                face_image = Image.fromarray(face_crop)
                face_image = face_image.resize((160, 160))

                # Save face
                save_file_name = f"{os.path.splitext(img_file)[0]}_{i}.jpg"

                save_file_path = os.path.join(save_path, save_file_name)

                face_image.save(save_file_path)

                print(f"Saved: {save_file_name}")

                # Draw rectangle for preview
                cv2.rectangle(
                    image,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            # Show image preview
            cv2.imshow("Face Detection", image)

            # Wait 500 ms
            cv2.waitKey(500)

    print("\nFace Extraction Completed Successfully")

    cv2.destroyAllWindows()

# Run Function

extract_faces()