
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

# Load trained model
MODEL_PATH = "models/handwritten_character_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)


# Predict handwritten character
def predict_character(image):

    image = image.convert("L")

    # Invert image colors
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

    # Resize character
    image.thumbnail((20, 20))

    # Create 28x28 canvas
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    # Correct EMNIST orientation
    image_array = np.array(canvas)
    image_array = np.transpose(image_array)

    # Normalize
    image_array = image_array.astype("float32") / 255.0

    image_array = image_array.reshape(1, 28, 28, 1)

    # Prediction
    predictions = model.predict(image_array, verbose=0)

    predicted_index = np.argmax(predictions)
    predicted_character = chr(predicted_index + 65)

    confidence = np.max(predictions) * 100

    return predicted_character, confidence


# Streamlit interface
st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Character Recognition")

st.write(
    "Upload a handwritten English alphabet image "
    "to recognize the character."
)

st.info("This application recognizes English letters A to Z.")

uploaded_file = st.file_uploader(
    "Upload your handwritten character image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")
    st.image(image, width=250)

    if st.button("Recognize Character"):

        try:
            character, confidence = predict_character(image)

            st.success("Prediction Completed!")

            st.subheader("Predicted Character")

            st.markdown(
                f"<h1 style='text-align:center;'>{character}</h1>",
                unsafe_allow_html=True
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

        except ValueError as error:
            st.error(str(error))
