import io
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms

# ------------------------------------------------------------
# FaunaScan — Animal Presence Detection
# Compatible with animal_presence_cnn.pth in this project ZIP.
# The checkpoint is a binary classifier:
#   0 = No animal
#   1 = Animal
# ------------------------------------------------------------

st.set_page_config(
    page_title="FaunaScan | Animal Presence",
    page_icon="🐾",
    layout="wide",
)

MODEL_PATH = Path(__file__).resolve().parent / "animal_presence_cnn.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
IMAGE_SIZE = 32
CLASS_NAMES = {0: "No animal", 1: "Animal"}


class AnimalCNN(nn.Module):
    """Must match AnimalCNN in Animal_Presence_Detection_CNN.ipynb exactly."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x).squeeze(1)


@st.cache_resource
def load_model(model_path: str, modified_time: float):
    """Load the raw state_dict supplied in the ZIP."""
    model = AnimalCNN().to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE)

    # The supplied ZIP contains a raw state_dict. This also accepts the
    # wrapped checkpoint format used by the notebook's save cell.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


preprocess = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def classify(image: Image.Image, model: nn.Module):
    image = ImageOps.exif_transpose(image).convert("RGB")
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logit = model(tensor)
        animal_probability = torch.sigmoid(logit).item()

    predicted_class = 1 if animal_probability >= 0.5 else 0
    confidence = (
        animal_probability if predicted_class == 1
        else 1.0 - animal_probability
    )
    return predicted_class, animal_probability, confidence


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🐾 FaunaScan")
    st.caption("Animal presence classification")
    st.divider()
    st.markdown("### About this model")
    st.write("A custom CNN trained for binary image classification.")
    st.markdown("**Class 1:** Animal")
    st.markdown("**Class 0:** No animal")
    st.divider()
    st.caption(f"Input: {IMAGE_SIZE} × {IMAGE_SIZE} RGB")
    st.caption("Architecture: Conv-BatchNorm CNN")
    st.caption(f"Runtime: {'GPU' if DEVICE.type == 'cuda' else 'CPU'}")
    st.caption("Academic demonstration · Not safety-critical")


# ------------------------------------------------------------
# Main interface
# ------------------------------------------------------------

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
    st.markdown(
        '<p class="muted">Choose a JPG, JPEG, or PNG image.</p>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    image = None
    if uploaded is not None:
        try:
            image = ImageOps.exif_transpose(
                Image.open(io.BytesIO(uploaded.getvalue()))
            ).convert("RGB")
            st.image(
                image,
                caption=f"Uploaded image · {image.width} × {image.height}",
                use_container_width=True,
            )
        except Exception:
            st.error("We couldn't read that image. Please upload another JPG or PNG.")

with result_col:
    st.markdown("### 02 · Classification")

    if not MODEL_PATH.is_file():
        st.markdown(
            '<div class="panel"><h3>Model file not found</h3>'
            '<p class="muted">Place <code>animal_presence_cnn.pth</code> '
            'in the same folder as <code>app.py</code>.</p></div>',
            unsafe_allow_html=True,
        )
    elif image is None:
        st.markdown(
            '<div class="panel"><h3>Waiting for an image</h3>'
            '<p class="muted">Upload a photo to begin.</p></div>',
            unsafe_allow_html=True,
        )
    elif st.button("✨  Analyze image", type="primary", use_container_width=True):
        try:
            with st.spinner("Running image through the CNN..."):
                model = load_model(
                    str(MODEL_PATH),
                    MODEL_PATH.stat().st_mtime,
                )
                predicted_class, p_animal, confidence = classify(image, model)

            if predicted_class == 1:
                st.markdown(
                    f'<div class="result-animal">'
                    f'<div class="eyebrow">Prediction · Class 1</div>'
                    f'<div class="result-title">🐾 Animal detected</div>'
                    f'<p class="muted">Animal probability: {p_animal:.1%}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-empty">'
                    f'<div class="eyebrow">Prediction · Class 0</div>'
                    f'<div class="result-title">🌿 No animal detected</div>'
                    f'<p class="muted">Animal probability: {p_animal:.1%}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("#### Confidence in predicted class")
            st.progress(float(confidence))
            st.metric("Predicted-class confidence", f"{confidence:.1%}")

            if 0.35 <= p_animal <= 0.65:
                st.warning(
                    "Borderline probability (close to 50%). "
                    "Treat this prediction with caution."
                )

            with st.expander("Probability breakdown"):
                st.write(f"Animal: **{p_animal:.1%}**")
                st.write(f"No animal: **{1.0 - p_animal:.1%}**")
                st.caption(
                    "Decision threshold: 50%. Confidence is not a guarantee "
                    "of correctness."
                )

        except Exception as exc:
            st.error("Prediction failed while loading or running the model.")
            st.exception(exc)


st.divider()
st.markdown("### How it works")
a, b, c = st.columns(3)

for col, number, title, description in [
    (a, "01", "Upload", "Select an image from your device."),
    (b, "02", "Preprocess", "Resize to 32 × 32 and apply CIFAR normalization."),
    (c, "03", "Predict", "The CNN logit is converted into a probability using sigmoid."),
]:
    with col:
        st.markdown(
            f'<div class="panel"><div class="eyebrow">Step {number}</div>'
            f'<h4>{title}</h4><p class="muted">{description}</p></div>',
            unsafe_allow_html=True,
        )

st.caption(
    "Model limitation: this checkpoint performs binary animal-presence "
    "classification; it does not identify animal species. It was trained "
    "on 32×32 images from CIFAR-10, CIFAR-100, and synthetic UI screens. "
    "Predictions on high-resolution or unfamiliar real-world images may "
    "be unreliable."
)
