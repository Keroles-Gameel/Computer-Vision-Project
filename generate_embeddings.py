import os
import numpy as np
from PIL import Image
from keras_facenet import FaceNet
import pickle

# Paths

DATASET_PATH = "Dataset"

# Load FaceNet

print("Loading FaceNet Model...")

embedder = FaceNet()

print("FaceNet Loaded Successfully")

# Prepare Dataset

X = []
y = []

# Loop through each person
for person_name in os.listdir(DATASET_PATH):

    person_folder = os.path.join(DATASET_PATH, person_name)

    # Skip non-folder
    if not os.path.isdir(person_folder):
        continue

    print(f"\nProcessing: {person_name}")

    # Loop through images
    for img_file in os.listdir(person_folder):

        img_path = os.path.join(person_folder, img_file)

        try:

            # Open image
            image = Image.open(img_path)

            # Convert to RGB
            image = image.convert("RGB")

            # Resize
            image = image.resize((160, 160))

            # Convert to numpy array
            image = np.asarray(image)

            # Expand dimensions
            image = np.expand_dims(image, axis=0)

            # Generate embedding
            embedding = embedder.embeddings(image)

            # Save embedding + label
            X.append(embedding[0])
            y.append(person_name)

            print(f"Embedding Generated: {img_file}")

        except Exception as e:

            print(f"Error processing {img_file}")
            print(e)

# Convert to Arrays

X = np.asarray(X)
y = np.asarray(y)

print("\nDataset Ready")
print("X Shape:", X.shape)
print("y Shape:", y.shape)

# Save Embeddings

with open("Models/embeddings.pkl", "wb") as f:

    pickle.dump((X, y), f)

print("\nEmbeddings Saved Successfully")