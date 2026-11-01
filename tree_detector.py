from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import os

# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = "best (4).pt"

# Change ONLY this when testing another image
IMAGE_PATH = "C:\Tree_enumeration_project\images (4).jpg"

OUTPUT_DIR = "tree_detection_output"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "result.jpg")

CONFIDENCE_THRESHOLD = 0.25

# Final displayed image size
OUTPUT_SIZE = (900,900)


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading tree detection model...")

model = YOLO(MODEL_PATH)


# ==========================================
# RUN TREE DETECTION
# ==========================================

print(f"Testing image: {IMAGE_PATH}")

results = model.predict(
    source=IMAGE_PATH,
    conf=CONFIDENCE_THRESHOLD,
    verbose=False
)

result = results[0]

# Count detected trees
tree_count = len(result.boxes)

print(f"\nTotal Trees Detected: {tree_count}")


# ==========================================
# CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# DRAW BOUNDING BOXES
# ==========================================

# labels=False removes "Tree 0.43" etc.
# conf=False removes confidence values
annotated = result.plot(
    labels=False,
    conf=False
)

# Convert OpenCV image to PIL
image = Image.fromarray(annotated[:, :, ::-1])


# ==========================================
# RESIZE OUTPUT IMAGE
# ==========================================

image = image.resize(
    OUTPUT_SIZE,
    Image.Resampling.LANCZOS
)

draw = ImageDraw.Draw(image)


# ==========================================
# FONT
# ==========================================

try:
    font = ImageFont.truetype("arial.ttf", 42)
except:
    font = ImageFont.load_default()


# ==========================================
# ADD TREE COUNT
# ==========================================

text = f"Total Trees Detected: {tree_count}"

bbox = draw.textbbox(
    (0, 0),
    text,
    font=font
)

padding = 18

text_width = bbox[2] - bbox[0]
text_height = bbox[3] - bbox[1]

box_width = text_width + (padding * 2)
box_height = text_height + (padding * 2)

# White background
draw.rectangle(
    (
        20,
        20,
        20 + box_width,
        20 + box_height
    ),
    fill="white"
)

# Black text
draw.text(
    (
        20 + padding,
        20 + padding
    ),
    text,
    fill="black",
    font=font
)


# ==========================================
# SAVE FINAL OUTPUT
# ==========================================

image.save(
    OUTPUT_FILE,
    quality=95
)

print(f"Output saved to: {OUTPUT_FILE}")
print(f"Image size: {OUTPUT_SIZE[0]} x {OUTPUT_SIZE[1]}")