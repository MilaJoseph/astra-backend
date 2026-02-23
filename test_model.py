import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# ===== Load Model =====
model = tf.keras.models.load_model("morph_model.h5")

# ===== Path to test image =====
img_path = "testr3.jpg"   # <-- change this to your image path

# ===== Preprocess Image =====
IMG_SIZE = 224

img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ===== Predict =====
prediction = model.predict(img_array)[0][0]

# ===== Output Result =====
if prediction > 0.5:
    print("Prediction: REAL IMAGE")
    print("Confidence:", prediction)
else:
    print("Prediction: MORPHED IMAGE")
    print("Confidence:", 1 - prediction)
