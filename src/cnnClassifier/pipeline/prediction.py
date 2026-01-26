import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
import os


class PredictionPipeline:
    def __init__(self, filename):
        self.filename = filename
        self.model = load_model(
            os.path.join("artifacts", "training", "model.h5")
        )

    def predict(self):
        test_image = image.load_img(self.filename, target_size=(224, 224))
        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)

        test_image = preprocess_input(test_image)

        preds = self.model.predict(test_image)
        print("RAW PREDICTION:", preds)

        if preds.shape[-1] == 1:
            confidence = preds[0][0]
            prediction = "Normal" if confidence >= 0.5 else "Adenocarcinoma Cancer"
        else: 
            class_id = np.argmax(preds, axis=1)[0]
            CLASS_NAMES = {
                0: "Adenocarcinoma Cancer",
                1: "Normal"
            }
            prediction = CLASS_NAMES[class_id]

        return [{"image": prediction}]
