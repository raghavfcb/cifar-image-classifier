import streamlit as st
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# --- Config ---
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

st.set_page_config(page_title="CIFAR-10 Classifier", page_icon="🔍", layout="centered")

# --- Load Model ---
@st.cache_resource
def load_model():
    model = torchvision.models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(1280, 10)
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    model.eval()
    return model

# --- Transform ---
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# --- UI ---
st.title("🔍 CIFAR-10 Image Classifier")
st.markdown("Upload an image and the model will classify it into one of 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, or truck.")
st.markdown("---")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Classify"):
        try:
            model = load_model()
        except FileNotFoundError:
            st.error("model.pth not found. Please train the model first by running classifier.py")
            st.stop()

        input_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_class = CLASSES[probabilities.argmax()]
        confidence = probabilities.max().item() * 100

        st.markdown("---")
        st.subheader(f"Prediction: **{predicted_class.upper()}**")
        st.metric("Confidence", f"{confidence:.1f}%")

        st.markdown("#### All class probabilities")
        probs = probabilities.numpy()
        colors = ["#2ecc71" if c == predicted_class else "#3498db" for c in CLASSES]

        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(CLASSES, probs * 100, color=colors)
        ax.set_xlabel("Probability (%)")
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        for bar, prob in zip(bars, probs):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f"{prob*100:.1f}%", va="center", fontsize=9)
        st.pyplot(fig)
else:
    st.info("Upload a JPG or PNG image to get started.")

st.markdown("---")
st.caption("Built with PyTorch + MobileNetV2 · Transfer Learning on CIFAR-10 · Trained for 5 epochs")