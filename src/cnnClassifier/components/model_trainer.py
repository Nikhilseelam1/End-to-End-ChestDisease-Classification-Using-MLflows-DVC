
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.applications.vgg16 import preprocess_input

from cnnClassifier.entity.config_entity import TrainingConfig


class Training:

    def __init__(self, config: TrainingConfig):
        self.config = config

    def get_base_model(self):
        self.model = tf.keras.models.load_model(
            self.config.updated_base_model_path
        )

    def train_valid_generator(self):

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear",
            class_mode="categorical"
        )

        if self.config.params_is_augmentation:
            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                preprocessing_function=preprocess_input,
                rotation_range=20,
                horizontal_flip=True,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1
            )
        else:
            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                preprocessing_function=preprocess_input
            )

        self.train_generator = train_datagenerator.flow_from_directory(
            directory="artifacts/split_data/train",
            shuffle=True,
            seed=42,
            **dataflow_kwargs
        )

        # Validation data: preprocessing only, no augmentation
        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=preprocess_input
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory="artifacts/split_data/val",
            shuffle=False,
            **dataflow_kwargs
        )

        print("Class indices:", self.train_generator.class_indices)

        if self.train_generator.class_indices != self.valid_generator.class_indices:
            raise ValueError("Training and validation class mappings do not match.")

    @staticmethod
    def save_model(path: Path, model: tf.keras.Model):
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)

    def train(self):

        self.steps_per_epoch = (
            self.train_generator.samples + self.train_generator.batch_size - 1
        ) // self.train_generator.batch_size

        self.validation_steps = (
            self.valid_generator.samples + self.valid_generator.batch_size - 1
        ) // self.valid_generator.batch_size

        history = self.model.fit(
            self.train_generator,
            epochs=self.config.params_epochs,
            steps_per_epoch=self.steps_per_epoch,
            validation_data=self.valid_generator,
            validation_steps=self.validation_steps
        )

        self.save_model(
            path=self.config.trained_model_path,
            model=self.model
        )

        print("Training completed. Model saved successfully.")

        return history
