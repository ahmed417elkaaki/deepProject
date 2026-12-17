import io
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms

st.set_page_config(page_title="FaunaScan | Animal Presence", page_icon="🐾", layout="wide")
MODEL_PATH = Path(__file__).parent / "animal_presence_cnn.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

class AnimalCNN(nn.Module):
    # Keep this architecture identical to the training notebook.
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(128, 256, 3, padding=1), nn.GroupNorm(16, 256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x))).squeeze(1)

@st.cache_resource
def load_model(path, modified_time):
    model = AnimalCNN().to(DEVICE)
    checkpoint = torch.load(path, map_location=DEVICE)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model

preprocess = transforms.Compose([
    transforms.Resize(32),
    transforms.CenterCrop(32),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def classify(image, model):
    image = ImageOps.exif_transpose(image).convert("RGB")
    x = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        p_animal = torch.sigmoid(model(x)).item()
    label = int(p_animal >= 0.5)
    confidence = p_animal if label else 1 - p_animal
    return label, p_animal, confidence

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#0b1220;color:#edf2f7;}
[data-testid="stSidebar"] {background:#101b2d;border-right:1px solid #26354b;}
.hero {padding:1.6rem 1.8rem;border-radius:22px;background:linear-gradient(120deg,#142b3b,#173c3c 58%,#20364a);border:1px solid #315365;margin-bottom:1.4rem;}
.eyebrow {color:#7dd3b0;text-transform:uppercase;letter-spacing:.15em;font-size:.72rem;font-weight:700;}
.hero h1 {font-family:'Manrope',sans-serif;color:#f4fbf8;font-size:clamp(2rem,4vw,3.1rem);margin:.45rem 0;}
.hero p,.muted {color:#b5c8d1;}
.panel {background:#121f31;border:1px solid #293c52;border-radius:18px;padding:1.2rem;}
.result-animal {background:#12352f;border:1px solid #287b63;border-radius:18px;padding:1.25rem;}
.result-empty {background:#332b1a;border:1px solid #80672c;border-radius:18px;padding:1.25rem;}
.result-title {font-family:'Manrope',sans-serif;font-size:1.55rem;font-weight:800;color:#f6fbff;}
div[data-testid="stFileUploader"] section {background:#142238;border:1px dashed #47617c;border-radius:16px;}
.stButton>button[kind="primary"] {background:#59c49a;color:#09251d;border:0;border-radius:12px;font-weight:800;min-height:3rem;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🐾 FaunaScan")
    st.caption("Animal presence classification")
    st.divider()
    st.markdown("### About this model")
    st.write("A custom convolutional neural network for binary image classification.")
    st.markdown("**Class 1:** Animal")
    st.markdown("**Class 0:** No animal")
    st.divider()
    st.caption("Input: 32 × 32 RGB")
    st.caption("Architecture: 4 convolutional blocks (from scratch)")
    st.caption(f"Runtime: {'GPU' if DEVICE.type == 'cuda' else 'CPU'}")
    st.caption("Academic demonstration · Not safety-critical")

st.markdown("""
<div class="hero">
  <div class="eyebrow">Computer vision · Binary classification</div>
  <h1>See what’s in the picture.</h1>
  <p>Upload an image and let the CNN estimate whether an animal is present.
  Preview your photo, run the model, and inspect its probability score.</p>
</div>
""", unsafe_allow_html=True)

upload_col, result_col = st.columns([1.05, .95], gap="large")
with upload_col:
    st.markdown("### 01 · Upload an image")
    st.markdown('<p class="muted">Choose a JPG, JPEG, or PNG image.</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    image = None
    if uploaded:
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(uploaded.getvalue()))).convert("RGB")
            st.image(image, caption=f"Uploaded image · {image.width} × {image.height}", use_container_width=True)
        except Exception:
            st.error("We couldn't read that image. Please upload another JPG or PNG.")

with result_col:
    st.markdown("### 02 · Classification")
    if not MODEL_PATH.exists():
        st.markdown('<div class="panel"><h3>Model not connected yet</h3><p class="muted">Add <code>animal_presence_cnn.pth</code> beside <code>app.py</code>. Generate it by running the notebook save-model cell.</p></div>', unsafe_allow_html=True)
        st.info("The interface is ready; the trained weights are needed to make predictions.")
    elif image is None:
        st.markdown('<div class="panel"><h3>Waiting for an image</h3><p class="muted">Upload a photo to begin.</p></div>', unsafe_allow_html=True)
    elif st.button("✨  Analyze image", type="primary", use_container_width=True):
        try:
            with st.spinner("Running image through the CNN..."):
                model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
                label, p_animal, confidence = classify(image, model)
            if label:
                st.markdown(f'<div class="result-animal"><div class="eyebrow">Prediction · Class 1</div><div class="result-title">🐾 Animal detected</div><p class="muted">Animal probability: {p_animal:.1%}</p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-empty"><div class="eyebrow">Prediction · Class 0</div><div class="result-title">🌿 No animal detected</div><p class="muted">Animal probability: {p_animal:.1%}</p></div>', unsafe_allow_html=True)
            st.markdown("#### Confidence in predicted class")
            st.progress(float(confidence))
            st.metric("Predicted-class confidence", f"{confidence:.1%}")
            if 0.35 <= p_animal <= 0.65:
                st.warning("Borderline probability (close to 50%). Treat this prediction with caution.")
            with st.expander("Probability breakdown"):
                st.write(f"Animal: **{p_animal:.1%}**")
                st.write(f"No animal: **{1-p_animal:.1%}**")
                st.caption("Decision threshold: 50%. Confidence is not a guarantee of correctness.")
        except Exception as exc:
            st.error("Prediction failed. Confirm the checkpoint matches the notebook architecture.")
            st.exception(exc)

st.divider()
st.markdown("### How it works")
a, b, c = st.columns(3)
for col, n, title, desc in [
    (a, "01", "Upload", "Select an image from your device."),
    (b, "02", "Preprocess", "Resize to 32 × 32 and normalize."),
    (c, "03", "Predict", "CNN output is converted to a probability using sigmoid."),
]:
    with col:
        st.markdown(f'<div class="panel"><div class="eyebrow">Step {n}</div><h4>{title}</h4><p class="muted">{desc}</p></div>', unsafe_allow_html=True)

st.caption("Model limitation: trained from scratch on 32×32 images from CIFAR-10, CIFAR-100 (including humans, everyday objects, scenes, and 45 animal species), and synthetic UI screens. High-resolution or unfamiliar real-world images may still have errors.")
