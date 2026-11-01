
from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = Path(r"C:\Tree_enumeration_project")
MODEL_PATH = PROJECT_DIR / "ground_trunk_model" / "trunk_best.pt"

# Change this to the full path of your forest test image.
IMAGE_PATH = Path(r"C:\Users\nayak\Downloads\images (1).jpg")
OUTPUT_DIR = PROJECT_DIR / "trunk_test_results"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Test image not found: {IMAGE_PATH}\n"
        "Copy your forest image into the project folder and name it "
        "'test_forest.jpg', or update IMAGE_PATH in this script."
    )

model = YOLO(str(MODEL_PATH))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

settings = [
    (0.25, 640),
    (0.10, 640),
    (0.25, 1280),
    (0.10, 1280),
    (0.15, 640),
    (0.15, 1280),
]

print("\nTREE-TRUNK MODEL TEST")
print("-" * 55)

for confidence, image_size in settings:
    results = model.predict(
        source=str(IMAGE_PATH),
        conf=confidence,
        imgsz=image_size,
        save=False,
        verbose=False,
    )

    result = results[0]
    count = len(result.boxes) if result.boxes is not None else 0

    annotated_path = (
        OUTPUT_DIR
        / f"conf_{confidence}_imgsz_{image_size}.jpg"
    )

    result.save(filename=str(annotated_path))

    print(
        f"Confidence={confidence:.2f}, "
        f"Image size={image_size}, "
        f"Detections={count}"
    )
    print(f"Annotated image: {annotated_path}")

print("-" * 55)
print("Testing complete.")
