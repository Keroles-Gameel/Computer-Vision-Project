import pickle
import numpy as np
from sklearn.preprocessing import Normalizer
from sklearn.svm import SVC

# Load Embeddings

print("Loading Embeddings...")

with open("Models/embeddings.pkl", "rb") as f:

    X, y = pickle.load(f)

print("Embeddings Loaded Successfully")

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# Normalize Embeddings

print("\nNormalizing Embeddings...")

normalizer = Normalizer(norm='l2')

X = normalizer.transform(X)

print("Normalization Completed")

# Train SVM Classifier

print("\nTraining SVM Classifier...")

classifier = SVC(
    kernel='linear',
    probability=True
)

classifier.fit(X, y)

print("Training Completed Successfully")

# Save Classifier

with open("Models/face_classifier.pkl", "wb") as f:

    pickle.dump(classifier, f)

print("\nClassifier Saved Successfully")

# Save Normalizer

with open("Models/normalizer.pkl", "wb") as f:

    pickle.dump(normalizer, f)

print("Normalizer Saved Successfully")