
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = "models/handwritten_character_model.keras"

# Load trained CNN model
model = tf.keras.models.load_model(MODEL_PATH)


def predict_character(image_path):

    # Open image in grayscale
    image = Image.open(image_path).convert("L")

    # Convert black handwriting to white foreground
    image = ImageOps.invert(image)

    # Find character boundaries
    image_array = np.array(image)
    rows, cols = np.where(image_array > 30)

    if len(rows) == 0:
        raise ValueError("No handwritten character found!")

    # Crop character
    image = image.crop((
        cols.min(),
        rows.min(),
        cols.max() + 1,
        rows.max() + 1
    ))

    # Resize while maintaining proportions
    image.thumbnail((20, 20))

    # Center character on a 28x28 black background
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    # Convert to NumPy array
    image_array = np.array(canvas)

    # Match EMNIST training orientation
    image_array = np.transpose(image_array)

    # Normalize pixel values
    image_array = image_array.astype("float32") / 255.0

    # Add batch and channel dimensions
    image_array = image_array.reshape(1, 28, 28, 1)

    # Predict character
    predictions = model.predict(image_array, verbose=0)

    predicted_index = np.argmax(predictions)
    predicted_character = chr(predicted_index + 65)

    confidence = np.max(predictions) * 100

    return predicted_character, confidence


if __name__ == "__main__":

    image_path = input("Enter handwritten image path: ")

    character, confidence = predict_character(image_path)

    print("\nPredicted Character:", character)
    print("Confidence:", round(confidence, 2), "%")
