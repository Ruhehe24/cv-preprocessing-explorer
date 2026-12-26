import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="CV Preprocessing Explorer", layout="wide")
st.title("Interactive Image Preprocessing & Augmentation Explorer")
st.write("Upload an image and tweak the sliders to inspect computer vision preprocessing in real time.")

uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)
    processed = img_np.copy()

    st.sidebar.header("Preprocessing Controls")

    # 1. CLAHE Contrast Enhancement
    use_clahe = st.sidebar.checkbox("Apply CLAHE (Contrast Enhancement)", value=True)
    if use_clahe:
        clip_limit = st.sidebar.slider("CLAHE Clip Limit", 1.0, 8.0, 2.0, 0.5)
        tile_grid = st.sidebar.slider("CLAHE Tile Grid Size", 2, 16, 8, 2)
        lab = cv2.cvtColor(processed, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
        cl = clahe.apply(l)
        processed = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)

    # 2. Gaussian Blur
    use_blur = st.sidebar.checkbox("Apply Gaussian Blur")
    if use_blur:
        ksize = st.sidebar.slider("Blur Kernel Size (odd)", 1, 21, 5, 2)
        processed = cv2.GaussianBlur(processed, (ksize, ksize), 0)

    # 3. Tiling / Slicing Overlay
    show_grid = st.sidebar.checkbox("Show Tiling / Slicing Grid")
    if show_grid:
        rows = st.sidebar.slider("Grid Rows", 2, 8, 3)
        cols = st.sidebar.slider("Grid Columns", 2, 8, 3)
        h, w, _ = processed.shape
        for i in range(1, rows):
            y = int(i * h / rows)
            cv2.line(processed, (0, y), (w, y), (0, 255, 0), 2)
        for j in range(1, cols):
            x = int(j * w / cols)
            cv2.line(processed, (x, 0), (x, h), (0, 255, 0), 2)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(img_np, use_container_width=True)
    with col2:
        st.subheader("Processed Image")
        st.image(processed, use_container_width=True)
else:
    st.info("Upload an image above to get started.")
