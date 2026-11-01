from ultralytics import YOLO
import cv2
import os

# ==============================
# SETTINGS
# ==============================

MODEL_PATH = "best.pt"
VIDEO_PATH = "Sample_Test_Video.mp4"

OUTPUT_DIR = "video_test"
OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    "tree_enumeration_result.mp4"
)

CONFIDENCE = 0.25

# ==============================
# LOAD MODEL
# ==============================

print("Loading tree detection model...")

model = YOLO(MODEL_PATH)

# ==============================
# OPEN VIDEO
# ==============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Video opened successfully")
print(f"Total Frames: {total_frames}")
print(f"FPS: {fps}")
print(f"Resolution: {width} x {height}")

# ==============================
# CREATE OUTPUT FOLDER
# ==============================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# CREATE VIDEO WRITER
# ==============================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

# ==============================
# TREE TRACKING
# ==============================

unique_tree_ids = set()

frame_number = 0

print("\nProcessing video...\n")

while True:

    success, frame = cap.read()

    if not success:
        break

    frame_number += 1

    # Track trees in current frame
    results = model.track(
        frame,
        persist=True,
        conf=CONFIDENCE,
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]

    # ==============================
    # GET TRACKING IDs
    # ==============================

    if result.boxes is not None and result.boxes.id is not None:

        tracking_ids = result.boxes.id.int().cpu().tolist()

        for tree_id in tracking_ids:
            unique_tree_ids.add(tree_id)

    # ==============================
    # DRAW DETECTIONS
    # ==============================

    annotated_frame = result.plot()

    # ==============================
    # RUNNING TREE COUNT
    # ==============================

    tree_count = len(unique_tree_ids)

    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (330, 70),
        (255, 255, 255),
        -1
    )

    cv2.putText(
        annotated_frame,
        f"Trees Detected: {tree_count}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2
    )

    # ==============================
    # FRAME NUMBER
    # ==============================

    cv2.putText(
        annotated_frame,
        f"Frame: {frame_number}/{total_frames}",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ==============================
    # SAVE FRAME TO OUTPUT VIDEO
    # ==============================

    out.write(annotated_frame)

    # Progress
    if frame_number % 25 == 0:
        print(
            f"Processed: {frame_number}/{total_frames} | "
            f"Trees detected: {tree_count}"
        )

# ==============================
# RELEASE RESOURCES
# ==============================

cap.release()
out.release()

# ==============================
# FINAL RESULT
# ==============================

final_tree_count = len(unique_tree_ids)

print("\n=================================")
print("       TREE ENUMERATION")
print("=================================")
print(f"Total Trees Detected: {final_tree_count}")
print("=================================")

print(f"\nOutput video saved to:")
print(os.path.abspath(OUTPUT_VIDEO))