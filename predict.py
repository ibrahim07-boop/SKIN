import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("model/skin_model.keras")

IMG_SIZE = 224

classes = ["acne", "normal"]  # بدّلهم حسب dataset ديالك

def predict_image(img_path):
    img = tf.keras.utils.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img = tf.keras.utils.img_to_array(img)
    img = np.expand_dims(img, axis=0) / 255.0

    pred = model.predict(img)[0]

    index = np.argmax(pred)
    confidence = pred[index]

    print("Prediction:", classes[index])
    print("Confidence:", confidence)

"""predict_image(r"data/train/acne/0_Skin.jpg")"""
predict_image("img_test/test7.jpg")