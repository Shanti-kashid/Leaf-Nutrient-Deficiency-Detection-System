import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model
model = load_model('leaf_model.h5')

# Class labels
classes = ['Healthy', 'Nitrogen', 'Potassium']

# Title
st.title("Leaf Nutrient Deficiency Detection")

# Upload image
uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:

    # Display image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_container_width=True)

    # Preprocess image
    img = img.resize((128,128))

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = img_array / 255.0

    # Prediction
    prediction = model.predict(img_array)

    # Get highest probability index
    result_index = np.argmax(prediction)

    # Get class name
    result = classes[result_index]

    # Confidence score
    confidence = prediction[0][result_index] * 100

    # Show output
    st.success(f"Prediction: {result}")

    st.info(f"Confidence: {confidence:.2f}%")


st.write(
    "This application detects nutrient deficiency in plant leaves using Deep Learning and CNN."
)

st.sidebar.title("About Project")

st.sidebar.write(
    "Leaf Nutrient Deficiency Detection using CNN"
)
