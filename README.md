# 🌳 ForestVision – AI-Powered Tree Enumeration System

**Application of Image Analytics for Tree Enumeration for Diversion of Forest Land**

ForestVision is an AI-powered tree detection and enumeration system that uses image analytics and deep learning to identify and count trees from aerial and ground-level photographs.

The system integrates three specialized YOLO11 detection models with a web-based interface, image processing capabilities, database storage and automated PDF report generation.

## 🎯 Project Objectives

- Automate tree detection and enumeration using image analytics.
- Identify trees from aerial and ground-level images.
- Detect visible tree trunks using a specialized detection model.
- Generate annotated images and tree detection counts.
- Maintain image analysis records using a database.
- Generate PDF reports for documentation and review.

## ✨ Key Features

- **Three AI Detection Models:** Aerial, ground-level and tree-trunk detection.
- **Image Upload:** Upload photographs for automated tree analysis.
- **Camera Integration:** Capture images using a webcam or phone camera through DroidCam.
- **AI-Based Detection:** Detect trees using trained YOLO11 models.
- **Annotated Results:** Display detected objects with bounding boxes.
- **Tree Enumeration:** Calculate counts from predicted detections.
- **Database Management:** Store original image and detection information using SQLite.
- **PDF Reports:** Generate downloadable forestry analysis reports.
- **Lazy Model Loading:** Load only the selected detection model to reduce simultaneous model memory usage.

## 🧠 AI Detection Models

The system integrates three independently trained YOLO-based detection models.

| Model | Function |
|---|---|
| Aerial Detection | Identifies trees from aerial photographs |
| Ground-Level Detection | Detects individual trees from ground-level photographs |
| Tree-Trunk Detection | Identifies visible tree trunks in close-range photographs |

### YOLO11 Prediction Configuration

Each model uses individually configured inference parameters.

| Parameter | Aerial | Ground-Level | Tree-Trunk |
|---|---:|---:|---:|
| Confidence Threshold | 0.12 | 0.25 | 0.15 |
| Image Size | 1280 | 1280 | 1280 |
| IoU Threshold | 0.65 | 0.50 | 0.50 |

### Model Management

The backend implements:

- Lazy loading of the selected YOLO model.
- Single-model caching.
- Replacement of the previously cached model.
- Thread locking to serialize model loading and prediction.
- Bounding-box extraction and detection result processing.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User] --> B[ForestVision Web Interface]
    B --> C[HTML CSS JavaScript]
    C --> D[Flask Backend]

    D --> E{Select Detection Model}

    E --> F[Aerial YOLO11]
    E --> G[Ground-Level YOLO11]
    E --> H[Tree-Trunk YOLO11]

    F --> I[Image Processing]
    G --> I
    H --> I

    I --> J[Bounding Boxes and Tree Counts]
    J --> K[Annotated Image]
    J --> L[SQLite Database]
    J --> M[PDF Report Generation]

    K --> N[Display Results]
    M --> O[Download PDF]
```

## 🛠️ Technology Stack

### Frontend
- HTML5
- CSS3
- JavaScript (Vanilla JavaScript)
- Fetch API
- Web MediaDevices API
- Canvas API

### Backend
- Python 3.11
- Flask
- Gunicorn

### Artificial Intelligence and Computer Vision
- Ultralytics YOLO11
- PyTorch
- OpenCV
- Pillow (PIL)
- NumPy

### Database and Reporting
- SQLite3
- ReportLab
- JSON

### Development and Version Control
- Visual Studio Code
- Git
- GitHub

## 📂 Project Structure

```text
Tree_enumeration_project/
│
├── backend/
│   ├── app.py
│   ├── uploads/
│   ├── outputs/
│   ├── original_images/
│   └── tree_database.db
│
├── tree_web/
│   ├── a.html
│   ├── b.css
│   └── c.js
│
├── ground_level_model/
│   └── best (4).pt
│
├── ground_trunk_model/
│   └── trunk_best.pt
│
├── best.pt
│
├── dataset/
├── dataset_2/
├── reports/
├── results/
├── runs/
│
├── requirements.txt
└── README.md
```

*The structure above highlights the main application and model paths. Additional dataset and experiment directories are maintained in the repository.*

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11
- Git
- A compatible browser
- Internet connection for installing dependencies

### 1. Clone the Repository

```bash
git clone https://github.com/Sudharshan275/tree-enumeration-project.git
```

### 2. Navigate to the Project

```bash
cd tree-enumeration-project
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the Application

From the project root:

```bash
python backend/app.py
```

### 6. Open the Application

Visit:

```text
http://localhost:5000
```

## 🔌 API Endpoints

The Flask backend provides the following routes:

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the ForestVision homepage |
| `/<path:filename>` | GET | Serves frontend files |
| `/api/detect` | POST | Processes uploaded images and performs detection |
| `/api/report` | POST | Generates a PDF analysis report |

### Detection API

**Endpoint:** `/api/detect`

**Method:** POST

**Request:** Multipart form data.

| Parameter | Description |
|---|---|
| `image` | Uploaded image |
| `model` | Selected detection model: aerial, ground or trunk |

The response includes detection information such as predicted tree count, model name and annotated image.

### Report API

**Endpoint:** `/api/report`

**Method:** POST

Generates a downloadable PDF report following a successful image analysis.

## 🗄️ Database

ForestVision uses SQLite3 for storing original image and detection information.

The database includes information such as:

- Image filename
- Image path
- Image dimensions
- Selected detection model
- Predicted tree count
- Detection information in JSON format
- Record creation timestamp

## 📸 Application Workflow

1. Open the ForestVision application.
2. Upload a forest photograph or capture an image using a connected camera.
3. Select one of the three detection models.
4. Run image analysis.
5. Review the predicted tree count and annotated image.
6. Generate and download the PDF report.

## ⚠️ Limitations and Considerations

- Detection performance depends on image quality, visibility and model predictions.
- Predicted counts may include false positives or missed detections.
- Tree-trunk detections do not necessarily represent unique individual trees.
- Detection results should be reviewed before being used for official forest enumeration decisions.
- The application currently uses a local SQLite database. Persistent storage should be configured separately for production deployment.

## 🚀 Future Enhancements

- Integration of geospatial information for tree mapping.
- Improved detection accuracy across different forest environments.
- Large-scale forest image analysis.
- Enhanced database and historical analysis capabilities.
- Interactive tree enumeration dashboards.
- Cloud deployment and persistent data storage.
## 👨‍💻 Developers

1. **Sudharshan J**
2. **Manmohan KS**
3. **Kishore M**

B.Tech – Information Science and Engineering

### Project Repository

[GitHub – Tree Enumeration Project](https://github.com/Sudharshan275/tree-enumeration-project)

---

**ForestVision – Every Tree Counts. 🌳**