
import os
import numpy as np

from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input


class PredictionPipeline:

    def __init__(self):
        model_path = os.path.join(
            "artifacts",
            "training",
            "model.h5"
        )

        self.model = load_model(model_path)

        self.class_names = {
            0: "Adenocarcinoma Cancer",
            1: "Normal"
        }

    def predict(self, pil_image: Image.Image):

        # Resize image
        test_image = pil_image.resize((224, 224))

        # Convert image to NumPy array
        test_image = np.array(test_image)

        # Add batch dimension
        test_image = np.expand_dims(test_image, axis=0)

        # Apply VGG16 preprocessing
        test_image = preprocess_input(test_image)

        # Model prediction
        preds = self.model.predict(test_image, verbose=0)

        print("RAW PREDICTION:", preds)

        if preds.shape[-1] == 1:

            confidence = float(preds[0][0])

            prediction = (
                "Normal"
                if confidence >= 0.5
                else "Adenocarcinoma Cancer"
            )

        else:

            class_id = int(np.argmax(preds, axis=1)[0])
            prediction = self.class_names[class_id]

        return [{"image": prediction}]
