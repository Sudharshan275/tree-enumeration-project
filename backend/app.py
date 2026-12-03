from pathlib import Path
from io import BytesIO
import base64
import json
import logging
import gc
import threading
import sqlite3
import uuid

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, send_file
from ultralytics import YOLO
from PIL import Image, ImageOps, UnidentifiedImageError
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


# ---------------------------------------------------------------------
# Paths and application setup
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
WEB_DIR = PROJECT_DIR / "tree_web"

AERIAL_MODEL_PATH = PROJECT_DIR / "best.pt"
GROUND_MODEL_PATH = PROJECT_DIR / "ground_level_model" / "best (4).pt"
TRUNK_MODEL_PATH = PROJECT_DIR / "ground_trunk_model" / "trunk_best.pt"

UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
ORIGINAL_IMAGES_DIR = BASE_DIR / "original_images"
DATABASE_PATH = BASE_DIR / "tree_database.db"

for directory in (UPLOAD_DIR, OUTPUT_DIR, ORIGINAL_IMAGES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
app.logger.setLevel(logging.INFO)
latest_report = {}


# ---------------------------------------------------------------------
# SQLite database
# ---------------------------------------------------------------------
def init_database():
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS original_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                model TEXT NOT NULL,
                tree_count INTEGER NOT NULL,
                detections_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.commit()


def save_image_record(filename, image_path, width, height, model, detections):
    count = len(detections)
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.execute(
            """
            INSERT INTO original_images
            (filename, image_path, width, height, model, tree_count, detections_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                str(image_path),
                int(width),
                int(height),
                model,
                count,
                json.dumps(detections),
            ),
        )
        connection.commit()
        return cursor.lastrowid


def get_saved_images(model):
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, filename, image_path, width, height, model,
                   tree_count, detections_json, created_at
            FROM original_images
            WHERE model = ?
            ORDER BY id DESC
            """,
            (model,),
        ).fetchall()
    return [dict(row) for row in rows]


init_database()


# ---------------------------------------------------------------------
# Lazy-load YOLO models (keep only the most recently selected model)
# ---------------------------------------------------------------------
MODEL_PATHS = {
    "aerial": AERIAL_MODEL_PATH,
    "ground": GROUND_MODEL_PATH,
    "trunk": TRUNK_MODEL_PATH,
}

MODEL_NAMES = {
    "aerial": "Aerial Model",
    "ground": "Ground-Level Model",
    "trunk": "Ground-Level Tree-Trunk Model",
}

PREDICTION_SETTINGS = {
    "aerial": {"confidence": 0.12, "image_size": 1280, "iou": 0.65},
    "ground": {"confidence": 0.25, "image_size": 1280, "iou": 0.50},
    "trunk": {"confidence": 0.15, "image_size": 1280, "iou": 0.25},
}

# Cache at most one model. The lock prevents concurrent requests from
# replacing a model while another request is using it.
MODELS = {}
MODEL_LOCK = threading.Lock()


def get_model(model_name):
    """Load the selected YOLO model and unload the previously cached model."""
    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model selection: {model_name}")

    model_path = MODEL_PATHS[model_name]
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Required {model_name} model file was not found: {model_path}"
        )

    if model_name not in MODELS:
        # Remove the previous model before loading another one to reduce RAM use.
        MODELS.clear()
        gc.collect()

        print(f"Loading {MODEL_NAMES[model_name]}...")
        MODELS[model_name] = YOLO(str(model_path))
        print(f"{MODEL_NAMES[model_name]} loaded successfully.")

    return MODELS[model_name]


# ---------------------------------------------------------------------
# Image feature matching
# ---------------------------------------------------------------------
def read_cv_image(image_path):
    """Read an image as BGR, returning None if OpenCV cannot read it."""
    image = cv2.imread(str(image_path))
    return image


def match_crop_to_saved_image(uploaded_image_path, model_name):
    """
    Try to match the uploaded image to a previously saved image using ORB
    features and a RANSAC homography.

    Returns a matched database row and homography only when the match passes
    conservative checks. This is not guaranteed to work for every crop.
    """
    query = read_cv_image(uploaded_image_path)
    if query is None:
        return None

    query_height, query_width = query.shape[:2]
    if query_width < 80 or query_height < 80:
        return None

    gray_query = cv2.cvtColor(query, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=5000)
    keypoints_query, descriptors_query = orb.detectAndCompute(gray_query, None)

    if descriptors_query is None or len(keypoints_query) < 12:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    best_match = None
    best_score = 0

    for record in get_saved_images(model_name):
        candidate_path = Path(record["image_path"])
        if not candidate_path.is_file():
            continue

        # The stored candidate should be at least as large as the uploaded
        # image in both dimensions for the common "crop from original" case.
        if record["width"] < query_width or record["height"] < query_height:
            continue

        candidate = read_cv_image(candidate_path)
        if candidate is None:
            continue

        gray_candidate = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
        keypoints_candidate, descriptors_candidate = orb.detectAndCompute(
            gray_candidate, None
        )
        if descriptors_candidate is None or len(keypoints_candidate) < 12:
            continue

        pairs = matcher.knnMatch(descriptors_query, descriptors_candidate, k=2)
        good = []
        for pair in pairs:
            if len(pair) == 2:
                first, second = pair
                if first.distance < 0.72 * second.distance:
                    good.append(first)

        if len(good) < 12:
            continue

        points_query = np.float32(
            [keypoints_query[m.queryIdx].pt for m in good]
        ).reshape(-1, 1, 2)
        points_candidate = np.float32(
            [keypoints_candidate[m.trainIdx].pt for m in good]
        ).reshape(-1, 1, 2)

        homography, inlier_mask = cv2.findHomography(
            points_query, points_candidate, cv2.RANSAC, 5.0
        )
        if homography is None or inlier_mask is None:
            continue

        inliers = int(inlier_mask.sum())
        # Conservative minimums reduce false matches; they may also reject
        # difficult images, which is safer than asserting a false match.
        if inliers < 10:
            continue

        inlier_ratio = inliers / max(len(good), 1)
        if inlier_ratio < 0.30:
            continue

        score = inliers
        if score > best_score:
            best_score = score
            best_match = {
                "record": record,
                "homography": homography,
                "inliers": inliers,
                "inlier_ratio": inlier_ratio,
            }

    return best_match


def extract_detections(result):
    """Convert YOLO boxes to JSON-safe pixel coordinates."""
    detections = []
    if result.boxes is None:
        return detections

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
        detections.append({
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2),
            "confidence": float(box.conf[0].cpu().item()),
            "class_id": int(box.cls[0].cpu().item()),
        })
    return detections


def suppress_duplicate_trunks(
    detections,
    horizontal_overlap_threshold=0.65,
    vertical_overlap_threshold=0.50,
    center_distance_ratio=0.35,
):
    """
    Suppress duplicate predictions that appear to describe the same vertical
    trunk. Highest-confidence boxes are retained first.

    This is a geometry-based post-processing heuristic, not a guarantee of
    one box per physical trunk. It is applied only to the trunk model.
    """
    if not detections:
        return []

    ordered = sorted(
        detections,
        key=lambda detection: detection["confidence"],
        reverse=True,
    )

    kept = []

    for candidate in ordered:
        cx1, cy1, cx2, cy2 = (
            candidate["x1"],
            candidate["y1"],
            candidate["x2"],
            candidate["y2"],
        )
        candidate_width = max(cx2 - cx1, 1.0)
        candidate_height = max(cy2 - cy1, 1.0)
        candidate_center_x = (cx1 + cx2) / 2.0

        is_duplicate = False

        for existing in kept:
            ex1, ey1, ex2, ey2 = (
                existing["x1"],
                existing["y1"],
                existing["x2"],
                existing["y2"],
            )
            existing_width = max(ex2 - ex1, 1.0)
            existing_height = max(ey2 - ey1, 1.0)
            existing_center_x = (ex1 + ex2) / 2.0

            intersection_width = max(
                0.0, min(cx2, ex2) - max(cx1, ex1)
            )
            intersection_height = max(
                0.0, min(cy2, ey2) - max(cy1, ey1)
            )

            horizontal_overlap = (
                intersection_width
                / max(min(candidate_width, existing_width), 1.0)
            )
            vertical_overlap = (
                intersection_height
                / max(min(candidate_height, existing_height), 1.0)
            )

            center_distance = abs(
                candidate_center_x - existing_center_x
            )
            close_centers = center_distance <= (
                center_distance_ratio
                * min(candidate_width, existing_width)
            )

            # Boxes are considered duplicates only when their horizontal
            # spans substantially overlap, their vertical spans overlap,
            # and their horizontal centers are close. This helps retain
            # neighbouring trunks whose boxes merely touch or cross.
            if (
                horizontal_overlap >= horizontal_overlap_threshold
                and vertical_overlap >= vertical_overlap_threshold
                and close_centers
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            kept.append(candidate)

    return kept


def draw_trunk_detections(image_path, detections):
    """Draw only the post-processed trunk detections on the source image."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"Could not read image for annotation: {image_path}")

    image_height, image_width = image.shape[:2]

    for detection in detections:
        x1 = max(0, min(int(round(detection["x1"])), image_width - 1))
        y1 = max(0, min(int(round(detection["y1"])), image_height - 1))
        x2 = max(0, min(int(round(detection["x2"])), image_width - 1))
        y2 = max(0, min(int(round(detection["y2"])), image_height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        confidence = detection["confidence"]
        label = f"Trunk {confidence:.2f}"

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2,
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2
        (label_width, label_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )

        label_y = max(y1, label_height + baseline + 4)
        cv2.rectangle(
            image,
            (x1, label_y - label_height - baseline - 4),
            (min(x1 + label_width + 6, image_width - 1), label_y + 2),
            (255, 0, 0),
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1 + 3, label_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return image


# ---------------------------------------------------------------------
# Website routes
# ---------------------------------------------------------------------
@app.get("/")
def index():
    if not (WEB_DIR / "a.html").is_file():
        return "Website file tree_web/a.html was not found.", 404
    return send_from_directory(WEB_DIR, "a.html")


@app.get("/<path:filename>")
def website_files(filename):
    return send_from_directory(WEB_DIR, filename)


# ---------------------------------------------------------------------
# Detection API
# ---------------------------------------------------------------------
@app.post("/api/detect")
def detect():
    global latest_report

    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Please choose an image first."}), 400

    safe_name = Path(uploaded.filename).name
    if safe_name in ("", ".", ".."):
        return jsonify({"error": "Invalid image filename."}), 400

    selected_model = request.form.get("model", "ground").strip().lower()
    if selected_model not in MODEL_NAMES:
        return jsonify({
            "error": "Invalid model selection. Choose aerial, ground, or trunk."
        }), 400

    # When a crop matches a saved image, "original" returns the full-scene
    # count. Use count_scope=crop to request the detections in the crop itself.
    count_scope = request.form.get("count_scope", "original").strip().lower()
    if count_scope not in {"original", "crop"}:
        return jsonify({
            "error": "Invalid count_scope. Choose original or crop."
        }), 400

    input_path = None
    normalized_path = None
    stored_image_path = None

    try:
        uploaded.stream.seek(0)
        with Image.open(uploaded.stream) as check_image:
            check_image.verify()
        uploaded.stream.seek(0)

        unique_name = f"{uuid.uuid4().hex}_{safe_name}"
        input_path = UPLOAD_DIR / unique_name
        uploaded.save(str(input_path))

        print("\n" + "=" * 55)
        print("NEW DETECTION REQUEST")
        print("Uploaded filename:", safe_name)
        print("Selected model:", MODEL_NAMES[selected_model])
        print("=" * 55)

        with Image.open(input_path) as original_image:
            original_image = ImageOps.exif_transpose(original_image).convert("RGB")
            image_width, image_height = original_image.size
            normalized_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_normalized.jpg"
            original_image.save(normalized_path, format="JPEG", quality=95)

        settings = PREDICTION_SETTINGS[selected_model]
        confidence = settings["confidence"]
        image_size = settings["image_size"]
        iou_threshold = settings["iou"]

        print("Image dimensions:", image_width, "x", image_height)
        print("Confidence threshold:", confidence)
        print("Inference image size:", image_size)
        print("IoU threshold:", iou_threshold)

        print("MODEL SETTINGS VERIFICATION")
        print("Selected model key:", selected_model)
        print("Active model:", MODEL_NAMES[selected_model])
        print("Actual confidence:", confidence)
        print("Actual IoU:", iou_threshold)

        # Serialize model loading and prediction so a concurrent request
        # cannot unload the model while it is being used.
        with MODEL_LOCK:
            active_model = get_model(selected_model)
            print("Model path:", MODEL_PATHS[selected_model])

            results = active_model.predict(
                source=str(normalized_path),
                imgsz=image_size,
                conf=confidence,
                iou=iou_threshold,
                verbose=False,
            )
        if not results:
            return jsonify({
                "error": "The model returned no prediction results."
            }), 500

        result = results[0]
        raw_detections = extract_detections(result)

        # Apply extra duplicate suppression only to the trunk model.
        # Aerial and ground-level tree detections remain unchanged.
        if selected_model == "trunk":
            crop_detections = suppress_duplicate_trunks(raw_detections)
            print(
                "Trunk boxes before duplicate suppression:",
                len(raw_detections),
            )
            print(
                "Trunk boxes after duplicate suppression:",
                len(crop_detections),
            )
        else:
            crop_detections = raw_detections

        crop_count = len(crop_detections)

        # Match against previously stored images BEFORE saving this upload,
        # so an image cannot match itself.
        match = match_crop_to_saved_image(normalized_path, selected_model)

        matched_original_id = None
        matched_original_filename = None
        original_count = None
        match_confidence = None

        if match:
            record = match["record"]
            matched_original_id = record["id"]
            matched_original_filename = record["filename"]
            original_count = int(record["tree_count"])
            match_confidence = {
                "inliers": match["inliers"],
                "inlier_ratio": round(match["inlier_ratio"], 3),
            }
            print(
                f"Matched upload to saved image ID {matched_original_id} "
                f"({matched_original_filename}); original count={original_count}"
            )
        else:
            # No confident match: treat this upload as a new reference image.
            # The user can later upload a crop and the system can try matching it.
            stored_image_name = f"{uuid.uuid4().hex}.jpg"
            stored_image_path = ORIGINAL_IMAGES_DIR / stored_image_name
            with Image.open(normalized_path) as image_to_store:
                image_to_store.save(stored_image_path, format="JPEG", quality=95)

            matched_original_id = save_image_record(
                safe_name,
                stored_image_path,
                image_width,
                image_height,
                selected_model,
                crop_detections,
            )
            matched_original_filename = safe_name
            original_count = crop_count
            print("Saved reference image ID:", matched_original_id)
            print("Saved tree detections:", crop_count)

        is_matched_crop = match is not None
        if is_matched_crop and count_scope == "original":
            displayed_count = original_count
            note = (
                f"This image matched saved original '{matched_original_filename}'. "
                f"The original-scene count is {original_count}; this upload itself "
                f"contains {crop_count} predicted detections."
            )
        elif is_matched_crop:
            displayed_count = crop_count
            note = (
                f"This image matched saved original '{matched_original_filename}'. "
                f"The crop contains {crop_count} predicted detections; the stored "
                f"original-scene count is {original_count}."
            )
        else:
            displayed_count = crop_count
            note = (
                "No saved original could be matched confidently. The count is "
                "the number of predicted boxes in this upload, not a guaranteed "
                "tree count. This image has been saved as a reference for future "
                "matching."
            )

        if selected_model == "ground":
            note += (
                f" Model settings: confidence={confidence}, image size={image_size}, "
                f"IoU={iou_threshold}. False positives and missed detections are possible."
            )
        elif selected_model == "trunk":
            note += " This model counts predicted trunk detections, not necessarily unique trees."

        if selected_model == "trunk":
            annotated_bgr = draw_trunk_detections(
                normalized_path,
                crop_detections,
            )
        else:
            annotated_bgr = result.plot()

        annotated_rgb = Image.fromarray(cv2.cvtColor(
            annotated_bgr, cv2.COLOR_BGR2RGB
        ))
        image_buffer = BytesIO()
        annotated_rgb.save(image_buffer, format="JPEG", quality=92)
        image_bytes = image_buffer.getvalue()
        image_b64 = base64.b64encode(image_bytes).decode("ascii")

        latest_report = {
            "filename": safe_name,
            "count": displayed_count,
            "crop_count": crop_count,
            "original_count": original_count,
            "model": MODEL_NAMES[selected_model],
            "annotated_bytes": image_bytes,
            "confidence": confidence,
            "image_size": image_size,
            "width": image_width,
            "height": image_height,
            "note": note,
            "matched_original": is_matched_crop,
            "matched_original_id": matched_original_id,
            "matched_original_filename": matched_original_filename,
            "match_confidence": match_confidence,
            "count_scope": count_scope,
            "iou": iou_threshold,
        }

        print("Crop detections:", crop_count)
        print("Displayed count:", displayed_count)
        print("Detection completed successfully.")
        print("=" * 55 + "\n")

        return jsonify({
            "filename": safe_name,
            "count": displayed_count,
            "crop_count": crop_count,
            "original_count": original_count,
            "count_scope": count_scope,
            "matched_original": is_matched_crop,
            "matched_original_id": matched_original_id,
            "matched_original_filename": matched_original_filename,
            "match_confidence": match_confidence,
            "model": selected_model,
            "model_name": MODEL_NAMES[selected_model],
            "status": "Analysis complete",
            "confidence": confidence,
            "image_size": image_size,
            "image_width": image_width,
            "image_height": image_height,
            "annotated_image": f"data:image/jpeg;base64,{image_b64}",
            "note": note,
        })

    except (UnidentifiedImageError, OSError) as exc:
        app.logger.exception("Image could not be processed")
        return jsonify({
            "error": f"The image could not be opened or processed: {exc}"
        }), 400

    except Exception as exc:
        app.logger.exception("Detection failed")
        return jsonify({"error": f"Detection failed: {exc}"}), 500

    finally:
        # Keep persistent copies in original_images; remove only temporary files.
        for path in (input_path, normalized_path):
            if path is not None and path.exists():
                try:
                    path.unlink()
                except OSError:
                    app.logger.warning("Could not remove temporary file: %s", path)


# ---------------------------------------------------------------------
# PDF report API
# ---------------------------------------------------------------------

@app.post("/api/report")
def report():
    if not latest_report:
        return jsonify({
            "error": "Analyze an image before generating a report."
        }), 400

    try:
        from datetime import datetime
        from xml.sax.saxutils import escape
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Image as PDFImage,
            Table,
            TableStyle,
            PageBreak,
            KeepTogether,
        )

        # -----------------------------------------------------
        # FORESTRY ANALYTICS THEME
        # -----------------------------------------------------
        FOREST = colors.HexColor("#174A35")
        LEAF = colors.HexColor("#367C52")
        PALE_GREEN = colors.HexColor("#EAF3EC")
        GOLD = colors.HexColor("#C7A45B")
        DARK = colors.HexColor("#24332B")
        MUTED = colors.HexColor("#68756D")
        LIGHT = colors.HexColor("#F4F7F4")
        WHITE = colors.white
        BORDER = colors.HexColor("#DCE5DE")

        report_time = datetime.now().strftime("%d %B %Y, %I:%M %p")
        report_id = datetime.now().strftime("TREE-%Y%m%d-%H%M%S")

        filename = str(latest_report.get("filename", "Unknown image"))
        model_name = str(latest_report.get("model", "Unknown model"))
        count = latest_report.get("count", 0)
        crop_count = latest_report.get("crop_count", count)
        original_count = latest_report.get("original_count")
        matched_filename = latest_report.get("matched_original_filename")
        note = escape(str(latest_report.get("note", "No additional notes.")))
        matched_original = bool(latest_report.get("matched_original", False))
        match_confidence = latest_report.get("match_confidence")
        count_scope = str(latest_report.get("count_scope", "original"))

        confidence = latest_report.get("confidence", "N/A")
        image_size = latest_report.get("image_size", "N/A")
        width = latest_report.get("width", "N/A")
        height = latest_report.get("height", "N/A")

        # -----------------------------------------------------
        # PDF DOCUMENT
        # -----------------------------------------------------
        pdf_buffer = BytesIO()

        document = SimpleDocTemplate(
            pdf_buffer,
            pagesize=A4,
            rightMargin=19 * mm,
            leftMargin=19 * mm,
            topMargin=22 * mm,
            bottomMargin=20 * mm,
            title="Professional Forestry Analytics Report",
            author="Tree Enumeration System",
        )

        styles = getSampleStyleSheet()

        styles.add(ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=32,
            textColor=WHITE,
            alignment=TA_LEFT,
            spaceAfter=12,
        ))

        styles.add(ParagraphStyle(
            name="CoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=18,
            textColor=colors.HexColor("#E3EEE5"),
        ))

        styles.add(ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=21,
            textColor=FOREST,
            spaceBefore=8,
            spaceAfter=10,
        ))

        styles.add(ParagraphStyle(
            name="Subheading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=15,
            textColor=LEAF,
            spaceBefore=5,
            spaceAfter=6,
        ))

        styles.add(ParagraphStyle(
            name="BodyTextCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=14,
            textColor=DARK,
            spaceAfter=7,
        ))

        styles.add(ParagraphStyle(
            name="SmallMuted",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=MUTED,
        ))

        styles.add(ParagraphStyle(
            name="KPIValue",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=27,
            textColor=FOREST,
            alignment=TA_CENTER,
        ))

        styles.add(ParagraphStyle(
            name="KPILabel",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=MUTED,
            alignment=TA_CENTER,
        ))

        story = []

        # -----------------------------------------------------
        # PAGE 1: COVER
        # -----------------------------------------------------
        story.append(Spacer(1, 22 * mm))

        cover_content = [
            Paragraph(
                "FORESTRY<br/>ANALYTICS",
                styles["CoverTitle"],
            ),
            Paragraph(
                "TREE ENUMERATION &amp; IMAGE ANALYSIS REPORT",
                styles["CoverSubtitle"],
            ),
            Spacer(1, 12 * mm),
            Paragraph(
                "Application of Image Analytics for Tree Enumeration "
                "for Diversion of Forest Land",
                styles["CoverSubtitle"],
            ),
            Spacer(1, 20 * mm),
            Paragraph(
                "<b>DETECTION SUMMARY</b>",
                styles["CoverSubtitle"],
            ),
            Spacer(1, 4 * mm),
            Paragraph(
                f"Reported count: <b>{count}</b>",
                styles["CoverSubtitle"],
            ),
            Paragraph(
                f"Detection model: <b>{model_name}</b>",
                styles["CoverSubtitle"],
            ),
            Paragraph(
                f"Report generated: {report_time}",
                styles["CoverSubtitle"],
            ),
        ]

        cover_table = Table(
            [[cover_content]],
            colWidths=[170 * mm],
        )

        cover_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), FOREST),
            ("BOX", (0, 0), (-1, -1), 1.5, GOLD),
            ("LEFTPADDING", (0, 0), (-1, -1), 14 * mm),
            ("RIGHTPADDING", (0, 0), (-1, -1), 14 * mm),
            ("TOPPADDING", (0, 0), (-1, -1), 15 * mm),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 15 * mm),
        ]))

        story.append(cover_table)
        story.append(Spacer(1, 12 * mm))

        story.append(Paragraph(
            "PURPOSE",
            styles["Subheading"],
        ))

        story.append(Paragraph(
            "This report documents the output of an image-based tree "
            "detection workflow. It presents the predicted detections, "
            "annotated image, model configuration, and any available "
            "original-image matching information.",
            styles["BodyTextCustom"],
        ))

        story.append(Spacer(1, 8 * mm))

        cover_metadata = [
            [
                Paragraph("<b>REPORT ID</b>", styles["SmallMuted"]),
                Paragraph("<b>INPUT IMAGE</b>", styles["SmallMuted"]),
            ],
            [
                Paragraph(report_id, styles["BodyTextCustom"]),
                Paragraph(filename, styles["BodyTextCustom"]),
            ],
        ]

        metadata_table = Table(
            cover_metadata,
            colWidths=[55 * mm, 115 * mm],
        )

        metadata_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))

        story.append(metadata_table)
        story.append(PageBreak())

        # -----------------------------------------------------
        # PAGE 2: EXECUTIVE SUMMARY
        # -----------------------------------------------------
        story.append(Paragraph(
            "01 | Executive Summary",
            styles["SectionTitle"],
        ))

        story.append(Paragraph(
            "The following indicators summarize the latest image analysis. "
            "Counts represent model-predicted detections and are not "
            "independent field verification.",
            styles["BodyTextCustom"],
        ))

        original_display = (
            str(original_count)
            if original_count is not None
            else "N/A"
        )

        kpi_data = [[
            Paragraph(str(count), styles["KPIValue"]),
            Paragraph(str(crop_count), styles["KPIValue"]),
            Paragraph(original_display, styles["KPIValue"]),
        ], [
            Paragraph("REPORTED COUNT", styles["KPILabel"]),
            Paragraph("UPLOAD DETECTIONS", styles["KPILabel"]),
            Paragraph("ORIGINAL COUNT", styles["KPILabel"]),
        ]]

        kpi_table = Table(
            kpi_data,
            colWidths=[56.6 * mm, 56.6 * mm, 56.6 * mm],
        )

        kpi_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PALE_GREEN),
            ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.7, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, 0), 12),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
            ("TOPPADDING", (0, 1), (-1, 1), 4),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
        ]))

        story.append(kpi_table)
        story.append(Spacer(1, 9 * mm))

        story.append(Paragraph(
            "Image and Model Details",
            styles["Subheading"],
        ))

        details = [
            ["Parameter", "Value"],
            ["Input image", filename],
            ["Detection model", model_name],
            ["Image dimensions", f"{width} × {height} pixels"],
            ["Confidence threshold", str(confidence)],
            ["Inference image size", str(image_size)],
            [
                "Original image match",
                (
                    f"CONFIRMED: {matched_filename or 'saved original'}"
                    if matched_original
                    else "No confident match found; count applies to this upload"
                ),
            ],
            [
                "Match evidence",
                (
                    f"{match_confidence.get('inliers', 'N/A')} inliers; "
                    f"ratio {match_confidence.get('inlier_ratio', 'N/A')}"
                    if matched_original and isinstance(match_confidence, dict)
                    else "Not available"
                ),
            ],
            ["Count scope", count_scope.title()],
        ]

        details_table = Table(
            details,
            colWidths=[58 * mm, 112 * mm],
            repeatRows=1,
        )

        details_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), FOREST),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("TEXTCOLOR", (0, 1), (-1, -1), DARK),
            ("BACKGROUND", (0, 1), (-1, -1), LIGHT),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))

        story.append(details_table)
        story.append(Spacer(1, 8 * mm))

        story.append(Paragraph(
            "Interpretation",
            styles["Subheading"],
        ))

        story.append(Paragraph(
            note,
            styles["BodyTextCustom"],
        ))

        story.append(PageBreak())

        # -----------------------------------------------------
        # PAGE 3: ANNOTATED DETECTION IMAGE
        # -----------------------------------------------------
        story.append(Paragraph(
            "02 | Visual Detection Analysis",
            styles["SectionTitle"],
        ))

        story.append(Paragraph(
            "The image below displays the detection output generated by "
            "the selected model. Bounding boxes indicate predicted objects.",
            styles["BodyTextCustom"],
        ))

        annotated_bytes = latest_report.get("annotated_bytes")

        if annotated_bytes:
            image_reader = ImageReader(BytesIO(annotated_bytes))
            image_width, image_height = image_reader.getSize()

            max_width = 170 * mm
            max_height = 165 * mm

            scale = min(
                max_width / image_width,
                max_height / image_height,
            )

            rendered_width = image_width * scale
            rendered_height = image_height * scale

            detection_image = PDFImage(
                BytesIO(annotated_bytes),
                width=rendered_width,
                height=rendered_height,
            )

            image_table = Table(
                [[detection_image]],
                colWidths=[170 * mm],
            )

            image_table.setStyle(TableStyle([
                ("BOX", (0, 0), (-1, -1), 0.8, BORDER),
                ("BACKGROUND", (0, 0), (-1, -1), WHITE),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))

            story.append(image_table)
        else:
            story.append(Paragraph(
                "No annotated image was available for this report.",
                styles["BodyTextCustom"],
            ))

        story.append(Spacer(1, 8 * mm))

        story.append(Paragraph(
            "Detection Notes",
            styles["Subheading"],
        ))

        story.append(Paragraph(
            "Automated detections may include missed objects or false "
            "positives. A model-predicted count should be reviewed before "
            "being used for official forest-diversion or field decisions.",
            styles["BodyTextCustom"],
        ))

        story.append(PageBreak())

        # -----------------------------------------------------
        # PAGE 4: METHODOLOGY AND LIMITATIONS
        # -----------------------------------------------------
        story.append(Paragraph(
            "03 | Methodology &amp; Limitations",
            styles["SectionTitle"],
        ))

        story.append(Paragraph(
            "Processing workflow",
            styles["Subheading"],
        ))

        workflow = [
            ["STEP", "PROCESS"],
            ["01", "Upload and validate the selected image."],
            ["02", "Run the selected YOLO detection model."],
            ["03", "Extract predicted bounding boxes and count them."],
            ["04", "Compare the upload with saved images when possible."],
            ["05", "Generate an annotated image and report summary."],
        ]

        workflow_table = Table(
            workflow,
            colWidths=[22 * mm, 148 * mm],
        )

        workflow_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), FOREST),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 1), (-1, -1), LIGHT),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))

        story.append(workflow_table)
        story.append(Spacer(1, 9 * mm))

        story.append(Paragraph(
            "Interpretation and limitations",
            styles["Subheading"],
        ))

        limitations = [
            "The reported count is based on predicted bounding boxes, "
            "not a guarantee of the exact number of physical trees.",
            "Crop matching depends on visual similarity and may fail when "
            "the crop is very small, blurred, rotated, or visually repetitive.",
            "An original-scene count should only be attributed to a crop "
            "when a reliable original-image match has been established.",
            "Image resolution, canopy overlap, lighting, and model "
            "performance can affect the final result.",
        ]

        for item in limitations:
            story.append(Paragraph(
                "- " + item,
                styles["BodyTextCustom"],
            ))

        story.append(Spacer(1, 7 * mm))

        closing_table = Table(
            [[
                Paragraph(
                    "<b>FORESTRY ANALYTICS</b><br/>"
                    "Image-based tree enumeration for review and analysis.",
                    styles["BodyTextCustom"],
                )
            ]],
            colWidths=[170 * mm],
        )

        closing_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PALE_GREEN),
            ("BOX", (0, 0), (-1, -1), 0.8, LEAF),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ]))

        story.append(closing_table)

        # -----------------------------------------------------
        # HEADERS AND FOOTERS
        # -----------------------------------------------------
        def draw_page_chrome(pdf_canvas, doc):
            pdf_canvas.saveState()

            page_width, page_height = A4

            if doc.page > 1:
                pdf_canvas.setStrokeColor(BORDER)
                pdf_canvas.setLineWidth(0.6)
                pdf_canvas.line(
                    19 * mm,
                    page_height - 14 * mm,
                    page_width - 19 * mm,
                    page_height - 14 * mm,
                )

                pdf_canvas.setFont("Helvetica-Bold", 8)
                pdf_canvas.setFillColor(FOREST)
                pdf_canvas.drawString(
                    19 * mm,
                    page_height - 11 * mm,
                    "TREE ENUMERATION | FORESTRY ANALYTICS",
                )

            pdf_canvas.setStrokeColor(BORDER)
            pdf_canvas.setLineWidth(0.6)
            pdf_canvas.line(
                19 * mm,
                14 * mm,
                page_width - 19 * mm,
                14 * mm,
            )

            pdf_canvas.setFont("Helvetica", 8)
            pdf_canvas.setFillColor(MUTED)

            pdf_canvas.drawString(
                19 * mm,
                9 * mm,
                f"Report ID: {report_id}",
            )

            pdf_canvas.drawRightString(
                page_width - 19 * mm,
                9 * mm,
                f"Page {doc.page}",
            )

            pdf_canvas.restoreState()

        document.build(
            story,
            onFirstPage=draw_page_chrome,
            onLaterPages=draw_page_chrome,
        )

        pdf_buffer.seek(0)

        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="forestry_analytics_report.pdf",
        )

    except Exception as exc:
        app.logger.exception("Professional PDF report generation failed")
        return jsonify({
            "error": f"Could not generate PDF report: {exc}"
        }), 500



@app.errorhandler(413)
def too_large(_error):
    return jsonify({
        "error": "Image is too large. Please upload an image under 20 MB."
    }), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)