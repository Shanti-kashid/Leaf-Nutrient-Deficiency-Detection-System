import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model('leaf_model.h5')

# Load image
img = image.load_img(
    'test_leaf.jpg',
    target_size=(128,128)
)

img_array = image.img_to_array(img)

img_array = np.expand_dims(img_array, axis=0)

img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

classes = ['Healthy', 'Nitrogen', 'Potassium']

result = classes[np.argmax(prediction)]

print("Prediction:", result)