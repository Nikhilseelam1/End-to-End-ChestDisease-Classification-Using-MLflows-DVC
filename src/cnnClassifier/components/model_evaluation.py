
import tensorflow as tf
import mlflow

from pathlib import Path
from tensorflow.keras.applications.vgg16 import preprocess_input

from cnnClassifier.entity.config_entity import EvaluationConfig
from cnnClassifier.utils.common import save_json


class Evaluation:

    def __init__(self, config: EvaluationConfig):
        self.config = config

    def _test_generator(self):

        # VGG16 preprocessing must match training and prediction
        test_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=preprocess_input
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear",
            class_mode="categorical"
        )

        self.test_generator = test_datagenerator.flow_from_directory(
            directory=str(self.config.training_data),
            shuffle=False,
            **dataflow_kwargs
        )

        print("Test class indices:", self.test_generator.class_indices)

    @staticmethod
    def load_model(path: Path) -> tf.keras.Model:
        return tf.keras.models.load_model(path)

    def evaluation(self):

        self.model = self.load_model(self.config.path_of_model)

        self._test_generator()

        self.score = self.model.evaluate(
            self.test_generator,
            verbose=1
        )

        self.save_score()

        print("\nTest evaluation completed.")
        print(f"Test Loss: {self.score[0]:.4f}")
        print(f"Test Accuracy: {self.score[1]:.4f}")

    def save_score(self):

        scores = {
            "test_loss": float(self.score[0]),
            "test_accuracy": float(self.score[1]),
            "test_samples": int(self.test_generator.samples),
            "class_indices": self.test_generator.class_indices
        }

        save_json(
            path=Path("scores.json"),
            data=scores
        )

    def log_into_mlflow(self):

        # MLflow logging is optional.
        # No external DagsHub server is required.
        if not self.config.mlflow_uri:
            print("MLflow logging skipped: no tracking URI configured.")
            return

        mlflow.set_tracking_uri(self.config.mlflow_uri)

        with mlflow.start_run():

            mlflow.log_params(dict(self.config.all_params))

            mlflow.log_metrics({
                "test_loss": float(self.score[0]),
                "test_accuracy": float(self.score[1])
            })

            mlflow.log_param(
                "test_samples",
                self.test_generator.samples
            )
