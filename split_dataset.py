
from pathlib import Path
import random
import shutil

SOURCE = Path("artifacts/data_ingestion/Chest-CT-Scan-data")
DESTINATION = Path("artifacts/split_data")

CLASSES = ["adenocarcinoma", "normal"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42

# Stop if a previous split already exists, to avoid mixing datasets.
if DESTINATION.exists():
    raise FileExistsError(
        f"{DESTINATION} already exists. Rename or remove it before creating a new split."
    )

random.seed(SEED)

for class_name in CLASSES:
    class_dir = SOURCE / class_name

    if not class_dir.exists():
        raise FileNotFoundError(f"Missing class folder: {class_dir}")

    images = [
        f for f in class_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if len(images) < 10:
        raise ValueError(f"Too few images in {class_name}: {len(images)}")

    random.shuffle(images)

    total = len(images)
    test_count = round(total * 0.15)
    val_count = round(total * 0.15)

    test_images = images[:test_count]
    val_images = images[test_count:test_count + val_count]
    train_images = images[test_count + val_count:]

    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images,
    }

    for split_name, split_images in splits.items():
        output_dir = DESTINATION / split_name / class_name
        output_dir.mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            shutil.copy2(image_path, output_dir / image_path.name)

        print(f"{split_name}/{class_name}: {len(split_images)} images")

print("\nDataset split completed successfully.")
print(f"Output directory: {DESTINATION}")
