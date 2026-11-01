// ForestVision frontend: DroidCam webcam + existing Flask detection/PDF APIs
"use strict";

const $ = id => document.getElementById(id);
const imageInput = $("imageInput"), cameraInput = $("cameraInput");
const previewImage = $("previewImage"), previewSection = $("previewSection");
const fileName = $("fileName"), analyzeButton = $("analyzeButton");
const resultsSection = $("resultsSection"), treeCount = $("treeCount");
const detectionStatus = $("detectionStatus"), resultImage = $("resultImage");
const matchNotice = $("matchNotice"), pdfButton = $("pdfButton");
const cameraSection = $("cameraSection"), cameraPreview = $("cameraPreview");
const cameraDeviceSelect = $("cameraDeviceSelect"), cameraStatus = $("cameraStatus");
const openCameraButton = $("openCameraButton"), captureCameraButton = $("captureCameraButton");
const stopCameraButton = $("stopCameraButton");

let selectedFile = null, previewURL = null, cameraStream = null;
let isAnalyzing = false, analysisCompleted = false;

const modelNames = {
  aerial: "Aerial Model",
  ground: "Ground-Level Model",
  trunk: "Ground-Level Tree-Trunk Model"
};

// Responsive navigation
$("menuToggle").addEventListener("click", () => $("navLinks").classList.toggle("active"));
document.querySelectorAll("#navLinks a").forEach(a =>
  a.addEventListener("click", () => $("navLinks").classList.remove("active"))
);

function clearResults() {
  analysisCompleted = false;
  resultsSection.hidden = true;
  treeCount.textContent = "--";
  detectionStatus.textContent = "Waiting";
  resultImage.removeAttribute("src");
  resultImage.hidden = true;
  matchNotice.textContent = "";
  matchNotice.hidden = true;
}

function selectImage(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) return alert("Please select a valid image.");
  if (file.size > 20 * 1024 * 1024) return alert("Image size must be less than 20 MB.");
  if (isAnalyzing) return;

  selectedFile = file;
  clearResults();
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = URL.createObjectURL(file);
  previewImage.src = previewURL;
  previewSection.hidden = false;
  fileName.textContent = `Selected: ${file.name}`;
  analyzeButton.disabled = false;
}

imageInput.addEventListener("change", () => selectImage(imageInput.files[0]));
cameraInput.addEventListener("change", () => selectImage(cameraInput.files[0]));

$("removeImage").addEventListener("click", () => {
  if (isAnalyzing) return;
  selectedFile = null;
  imageInput.value = "";
  cameraInput.value = "";
  previewSection.hidden = true;
  previewImage.removeAttribute("src");
  fileName.textContent = "No image selected";
  analyzeButton.disabled = true;
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  clearResults();
});

// Drag and drop
const uploadArea = $("uploadArea");
uploadArea.addEventListener("dragover", e => { e.preventDefault(); uploadArea.classList.add("drag-over"); });
uploadArea.addEventListener("dragleave", () => uploadArea.classList.remove("drag-over"));
uploadArea.addEventListener("drop", e => {
  e.preventDefault();
  uploadArea.classList.remove("drag-over");
  selectImage(e.dataTransfer.files[0]);
});

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }
  cameraPreview.pause();
  cameraPreview.srcObject = null;
  cameraStatus.textContent = "Camera stopped.";
  captureCameraButton.disabled = true;
  openCameraButton.disabled = false;
}

async function refreshCameraList() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter(d => d.kind === "videoinput");
  cameraDeviceSelect.replaceChildren();

  if (!cameras.length) throw new Error("No webcam detected. Check that DroidCam Client is running.");

  cameras.forEach((device, i) => {
    const option = document.createElement("option");
    option.value = device.deviceId;
    option.textContent = device.label || `Camera ${i + 1}`;
    cameraDeviceSelect.appendChild(option);
  });

  const droidcam = cameras.find(d => d.label.toLowerCase().includes("droidcam"));
  if (droidcam) cameraDeviceSelect.value = droidcam.deviceId;
}

async function startCamera() {

    if (!navigator.mediaDevices?.getUserMedia) {
        alert("Open the website using http://localhost:5000");
        return;
    }

    try {

        stopCamera();

        cameraSection.hidden = false;
        openCameraButton.disabled = true;
        cameraStatus.textContent = "Connecting to camera...";

        // Open the webcam only once.
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 1280 },
                height: { ideal: 720 }
            },
            audio: false
        });

        cameraPreview.srcObject = cameraStream;
        await cameraPreview.play();

        // Load camera names after permission is granted.
        await refreshCameraList();

        // Keep the dropdown synchronized with the active camera.
        const activeTrack = cameraStream.getVideoTracks()[0];
        const activeDeviceId = activeTrack.getSettings().deviceId;

        if (activeDeviceId) {
            cameraDeviceSelect.value = activeDeviceId;
        }

        cameraStatus.textContent =
            "Camera connected: " + activeTrack.label;

        captureCameraButton.disabled = false;

    } catch (error) {

        console.error("Camera error:", error);

        cameraStatus.textContent = error.message;

        stopCamera();

        alert("Could not start DroidCam: " + error.message);

    } finally {

        openCameraButton.disabled = false;

    }
}
async function changeCamera() {
  if (cameraStream) await startCamera();
}

function captureCameraImage() {
  if (!cameraStream || cameraPreview.readyState < 2 || !cameraPreview.videoWidth) {
    alert("Wait for the live video to appear, then capture.");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = cameraPreview.videoWidth;
  canvas.height = cameraPreview.videoHeight;
  canvas.getContext("2d").drawImage(cameraPreview, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(blob => {
    if (!blob) return alert("Image capture failed.");
    selectImage(new File([blob], "droidcam_capture.jpg", {
      type: "image/jpeg", lastModified: Date.now()
    }));
    cameraStatus.textContent = "Image captured and ready for analysis.";
    stopCamera();
  }, "image/jpeg", 0.95);
}

openCameraButton.addEventListener("click", startCamera);
captureCameraButton.addEventListener("click", captureCameraImage);
stopCameraButton.addEventListener("click", stopCamera);
cameraDeviceSelect.addEventListener("change", changeCamera);
window.addEventListener("beforeunload", stopCamera);

// Existing Flask detection endpoint remains /api/detect
analyzeButton.addEventListener("click", async () => {
  if (!selectedFile || isAnalyzing) return;
  const model = document.querySelector('input[name="model"]:checked')?.value || "ground";
  if (!modelNames[model]) return alert("Invalid detection model.");

  isAnalyzing = true;
  analysisCompleted = false;
  analyzeButton.disabled = true;
  analyzeButton.textContent = "Processing image...";
  detectionStatus.textContent = `Running ${modelNames[model]}...`;
  treeCount.textContent = "--";
  resultImage.hidden = true;
  resultsSection.hidden = false;
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const form = new FormData();
    form.append("image", selectedFile, selectedFile.name || "captured_image.jpg");
    form.append("model", model);

    const response = await fetch("/api/detect", { method: "POST", body: form });
    const text = await response.text();
    let data;
    try { data = JSON.parse(text); }
    catch { throw new Error("Invalid server response. Check the Flask backend."); }

    if (!response.ok) throw new Error(data.error || `Detection failed (HTTP ${response.status}).`);
    if (typeof data.count !== "number") throw new Error("Backend did not return a valid tree count.");
    if (!data.annotated_image) throw new Error("Backend did not return an annotated image.");

    treeCount.textContent = data.count;
    detectionStatus.textContent = data.model_name || modelNames[model];
    resultImage.src = data.annotated_image;
    resultImage.hidden = false;

    matchNotice.replaceChildren();
    matchNotice.hidden = false;
    const heading = document.createElement("h3");
    heading.textContent = data.matched_original === true ? "✓ Original Image Matched" : "Image Analysis Information";
    const message = document.createElement("p");
    message.textContent = data.note || "Image processing completed successfully.";
    matchNotice.append(heading, message);

    if (data.matched_original === true) {
      const p1 = document.createElement("p");
      p1.textContent = `Original-scene tree count: ${data.original_count ?? "Unavailable"}`;
      const p2 = document.createElement("p");
      p2.textContent = `Uploaded image detections: ${data.crop_count ?? "Unavailable"}`;
      matchNotice.append(p1, p2);
    }
    analysisCompleted = true;
  } catch (err) {
    console.error("Detection error:", err);
    detectionStatus.textContent = "Analysis failed";
    matchNotice.hidden = false;
    matchNotice.textContent = err.message;
    matchNotice.classList.add("error");
  } finally {
    isAnalyzing = false;
    analyzeButton.disabled = !selectedFile;
    analyzeButton.textContent = "✦ Analyse Image";
  }
});

// Existing Flask PDF endpoint remains /api/report
pdfButton.addEventListener("click", async () => {
  if (!analysisCompleted) return alert("Complete image detection before generating the report.");
  pdfButton.disabled = true;
  pdfButton.textContent = "Generating PDF...";
  try {
    const response = await fetch("/api/report", { method: "POST" });
    if (!response.ok) {
      let message = "Unable to generate PDF report.";
      try { message = (await response.json()).error || message; } catch {}
      throw new Error(message);
    }
    const blob = await response.blob();
    if (!blob.size) throw new Error("The generated PDF is empty.");
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "tree_enumeration_report.pdf";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  } catch (err) {
    alert(`PDF generation failed: ${err.message}`);
  } finally {
    pdfButton.disabled = false;
    pdfButton.textContent = "📄 Generate PDF Report";
  }
});

document.addEventListener("DOMContentLoaded", () => {
  clearResults();
  console.log("ForestVision ready: DroidCam + YOLO11 + PDF.");
});
