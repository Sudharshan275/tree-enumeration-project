
from pathlib import Path
from tkinter import Tk, filedialog

from ultralytics import YOLO

# Paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best (4).pt"
OUTPUT_DIR = BASE_DIR / "output"

# Check model
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Load trained ground-level tree model
print("Loading ground-level tree detection model...")
model = YOLO(str(MODEL_PATH))
print("Model loaded successfully!")

# Select a ground-level image
root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select a ground-level tree image",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
        ("All files", "*.*"),
    ],
)
root.destroy()

if not image_path:
    print("No image selected. Test cancelled.")
    raise SystemExit

# Run detection
print(f"\nTesting image: {image_path}")
results = model.predict(
    source=image_path,
    imgsz=640,
    conf=0.10,
    save=False,
    verbose=False,
)

result = results[0]

# Count detected tree boxes
tree_count = len(result.boxes)

# Save annotated image
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / f"{Path(image_path).stem}_detected.jpg"
result.save(filename=str(output_path))

# Display results
print("\n========== DETECTION RESULTS ==========")
print(f"Image: {Path(image_path).name}")
print(f"Detected tree instances: {tree_count}")
print(f"Annotated image saved to: {output_path}")
print("=======================================")
