import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
from flask import Flask, render_template, request, jsonify
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import base64
from io import BytesIO

# ─── Flask app ────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
MODELS_DIR  = os.path.join(os.path.dirname(__file__), 'models')
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 4

# ─── Load saved artefacts ─────────────────────────────────────────────────────
with open(os.path.join(MODELS_DIR, 'mri_class_names.pkl'), 'rb') as f:
    idx_to_class = pickle.load(f)

with open(os.path.join(MODELS_DIR, 'speech_scaler.pkl'), 'rb') as f:
    speech_scaler = pickle.load(f)

with open(os.path.join(MODELS_DIR, 'speech_encoder.pkl'), 'rb') as f:
    speech_encoder = pickle.load(f)

print("Artefacts loaded ✅")
print(f"Classes : {idx_to_class}")

# ─── Image transform ──────────────────────────────────────────────────────────
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ─── Model builders ───────────────────────────────────────────────────────────
def build_efficientnet(num_classes=NUM_CLASSES):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def build_resnet(num_classes=NUM_CLASSES):
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build_vgg(num_classes=NUM_CLASSES):
    m = models.vgg16(weights=None)
    m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    return m


def build_densenet(num_classes=NUM_CLASSES):
    m = models.densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    return m


# ─── Speech MLP ───────────────────────────────────────────────────────────────
class SpeechMLP(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super(SpeechMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ─── Hybrid Model ─────────────────────────────────────────────────────────────
class HybridModel(nn.Module):
    def __init__(self, speech_input_dim, num_mri_classes=4):
        super(HybridModel, self).__init__()

        # Image branch — EfficientNetB0 without final classifier
        self.image_branch = models.efficientnet_b0(weights=None)
        self.image_branch.classifier = nn.Identity()
        in_image_features = 1280

        # Speech branch — 3-layer MLP
        self.speech_branch = nn.Sequential(
            nn.Linear(speech_input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # Fusion classifier — concatenates both branches
        self.fusion = nn.Sequential(
            nn.Linear(in_image_features + 64, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_mri_classes)
        )

    def forward(self, image, speech):
        img_feat    = self.image_branch(image)
        speech_feat = self.speech_branch(speech)
        combined    = torch.cat([img_feat, speech_feat], dim=1)
        return self.fusion(combined)


# ─── Load models at startup ───────────────────────────────────────────────────
print("Loading models...")

# EfficientNet — used for GradCAM
effnet = build_efficientnet()
effnet.load_state_dict(
    torch.load(os.path.join(MODELS_DIR, 'efficientnet_b0.pth'), map_location=DEVICE)
)
effnet = effnet.to(DEVICE).eval()
print("EfficientNet loaded ✅")

# Hybrid model — used for final prediction
speech_input_dim = speech_scaler.mean_.shape[0]
hybrid = HybridModel(speech_input_dim).to(DEVICE)
hybrid.load_state_dict(
    torch.load(os.path.join(MODELS_DIR, 'hybrid_model.pth'), map_location=DEVICE)
)
hybrid = hybrid.eval()
print("Hybrid model loaded ✅")

# GradCAM — target last convolutional block of EfficientNet
target_layer = [effnet.features[-1]]
cam          = GradCAM(model=effnet, target_layers=target_layer)
print("GradCAM ready ✅")


# ─── Helper: convert numpy image to base64 string ─────────────────────────────
def image_to_base64(img_array):
    img_pil = Image.fromarray(img_array)
    buffer  = BytesIO()
    img_pil.save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{encoded}"


# ─── Helper: validate uploaded image ─────────────────────────────────────────
def validate_image(file):
    """
    Returns (img_pil, error_message).
    If valid MRI image → returns (PIL Image, None).
    If invalid         → returns (None, error string).
    """
    # ── Check 1: File extension ───────────────────────────────────────────────
    allowed_extensions = {'jpg', 'jpeg', 'png'}
    filename  = file.filename.lower()
    extension = filename.rsplit('.', 1)[-1] if '.' in filename else ''
    if extension not in allowed_extensions:
        return None, 'Invalid file type. Please upload a JPG or PNG image.'

    # ── Check 2: Open image ───────────────────────────────────────────────────
    try:
        img_pil = Image.open(file.stream).convert('RGB')
    except Exception:
        return None, 'Could not read the image. Please upload a valid image file.'

    # ── Check 3: Minimum size ─────────────────────────────────────────────────
    width, height = img_pil.size
    if width < 64 or height < 64:
        return None, 'Image too small. Please upload a proper MRI brain scan.'

    # ── Check 4: Aspect ratio (documents are very wide) ───────────────────────
    aspect_ratio = max(width, height) / min(width, height)
    if aspect_ratio > 2.5:
        return None, 'This looks like a document, not an MRI scan. Please upload a brain MRI image.'

    # ── Check 5: Brightness (certificates/documents are mostly white) ─────────
    img_array       = np.array(img_pil).astype(np.float32)
    mean_brightness = img_array.mean()
    if mean_brightness > 200:
        return None, 'Image is too bright. Please upload a brain MRI scan.'

    # ── Check 6: MRI-specific — must be near-grayscale ───────────────────────
    # Real MRI scans are grayscale — R, G, B channels are almost identical
    # Colourful images (photos, artwork, certificates) have high channel variance
    r_mean = img_array[:, :, 0].mean()
    g_mean = img_array[:, :, 1].mean()
    b_mean = img_array[:, :, 2].mean()

    # Maximum difference between any two channels
    channel_diff = max(
        abs(r_mean - g_mean),
        abs(g_mean - b_mean),
        abs(r_mean - b_mean)
    )

    # If channels differ by more than 15 — it is a colourful image, not MRI
    if channel_diff > 15:
        return None, 'This does not look like an MRI scan. MRI images are grayscale. Please upload a valid brain MRI image.'

    # ── Check 7: MRI-specific — must have dark background ────────────────────
    # MRI scans have mostly dark pixels (background is black)
    # Convert to grayscale and count dark pixels
    gray         = np.array(img_pil.convert('L')).astype(np.float32)
    dark_pixels  = np.sum(gray < 30)
    total_pixels = gray.size
    dark_ratio   = dark_pixels / total_pixels

    # MRI scans typically have 30–80% dark background pixels
    if dark_ratio < 0.20:
        return None, 'This does not look like an MRI scan. MRI images have a dark background. Please upload a valid brain MRI image.'

    # ── Check 8: MRI-specific — must have a bright central region ────────────
    # Brain in MRI appears as a bright region in the centre of the image
    # Check that the centre region is brighter than the edges
    h, w    = gray.shape
    center  = gray[h//4:3*h//4, w//4:3*w//4]
    edges   = np.concatenate([
        gray[:h//4, :].flatten(),
        gray[3*h//4:, :].flatten(),
        gray[:, :w//4].flatten(),
        gray[:, 3*w//4:].flatten()
    ])

    center_mean = center.mean()
    edge_mean   = edges.mean()

    # Centre should be brighter than edges in a brain MRI
    if center_mean < edge_mean + 5:
        return None, 'This does not look like a brain MRI scan. Please upload a valid MRI image.'

    # ── All checks passed ─────────────────────────────────────────────────────
    return img_pil, None


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ── Check image was uploaded ──────────────────────────────────────────
        if 'mri_image' not in request.files:
            return jsonify({'error': 'No MRI image uploaded.'}), 400

        file = request.files['mri_image']

        if file.filename == '':
            return jsonify({'error': 'No file selected.'}), 400

        # ── Validate image ────────────────────────────────────────────────────
        img_pil, error = validate_image(file)
        if error:
            return jsonify({'error': error}), 400

        # ── Prepare image for model ───────────────────────────────────────────
        img_resized  = img_pil.resize((224, 224))
        orig_np      = np.array(img_resized).astype(np.float32) / 255.0
        input_tensor = VAL_TRANSFORM(img_resized).unsqueeze(0).to(DEVICE)

        # ── Prepare speech features ───────────────────────────────────────────
        speech_data = request.form.get('speech_features', None)

        if speech_data and speech_data.strip():
            try:
                features      = np.array(
                    [float(x) for x in speech_data.strip().split(',')],
                    dtype=np.float32
                )
                features      = speech_scaler.transform(features.reshape(1, -1))
                speech_tensor = torch.tensor(features, dtype=torch.float32).to(DEVICE)
            except Exception:
                return jsonify({'error': 'Invalid speech features format. Please paste comma-separated numbers.'}), 400
        else:
            # No speech data — use zeros (image branch dominates)
            speech_tensor = torch.zeros(1, speech_input_dim).to(DEVICE)

        # ── Run Hybrid model prediction ───────────────────────────────────────
        with torch.no_grad():
            output     = hybrid(input_tensor, speech_tensor)
            probs      = torch.softmax(output, dim=1)[0].cpu().numpy()
            pred_idx   = int(np.argmax(probs))
            pred_class = idx_to_class[pred_idx]
            confidence = float(probs[pred_idx]) * 100

        # ── Generate GradCAM heatmap ──────────────────────────────────────────
        targets       = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
        cam_image     = show_cam_on_image(orig_np, grayscale_cam, use_rgb=True)

        # ── Convert images to base64 ──────────────────────────────────────────
        original_b64 = image_to_base64(np.array(img_resized))
        gradcam_b64  = image_to_base64(cam_image)

        # ── Build per-class probability dict ─────────────────────────────────
        class_probs = {
            idx_to_class[i]: round(float(probs[i]) * 100, 2)
            for i in range(NUM_CLASSES)
        }

        # ── Return JSON response ──────────────────────────────────────────────
        return jsonify({
            'prediction'   : pred_class,
            'confidence'   : round(confidence, 2),
            'class_probs'  : class_probs,
            'original_img' : original_b64,
            'gradcam_img'  : gradcam_b64,
            'speech_used'  : bool(speech_data and speech_data.strip())
        })

    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)