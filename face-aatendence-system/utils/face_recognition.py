import os
import cv2
import numpy as np
from deepface import DeepFace
from deepface.modules import verification
import config

model_name = config.MODEL_NAME

# Store dataset embeddings
embeddings = []


def load_dataset():

    dataset_path = config.DATASET_PATH

    print("Loading dataset embeddings...")

    for person in os.listdir(dataset_path):

        person_folder = os.path.join(dataset_path, person)

        if os.path.isdir(person_folder):

            for img_name in os.listdir(person_folder):

                img_path = os.path.join(person_folder, img_name)

                try:

                    embedding = DeepFace.represent(
                        img_path,
                        model_name=model_name,
                        enforce_detection=False
                    )[0]['embedding']

                    embeddings.append((person, embedding))

                except Exception as e:

                    print("Skipping image:", img_path)

    print("Dataset loaded successfully")
    print("Total embeddings:", len(embeddings))


def preprocess_face(face):

    if face is None or face.size == 0:
        return None

    height, width = face.shape[:2]

    # Upscale small faces (important for classroom detection)
    if width < 160 or height < 160:

        face = cv2.resize(face, (160, 160), interpolation=cv2.INTER_CUBIC)

    return face


def recognize_face(face):

    face = preprocess_face(face)

    if face is None:
        return None

    try:

        input_embedding = DeepFace.represent(
            face,
            model_name=model_name,
            enforce_detection=False
        )[0]['embedding']

        best_match = None
        best_distance = float("inf")

        for name, target_embedding in embeddings:

            distance = verification.find_cosine_distance(
                input_embedding,
                target_embedding
            )

            if distance < best_distance:

                best_distance = distance
                best_match = name

        threshold = verification.find_threshold(model_name, "cosine")

        if best_distance <= threshold:

            return best_match

        return None

    except Exception as e:

        return None