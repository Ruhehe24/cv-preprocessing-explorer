# CV Preprocessing Explorer

Live Demo: [cv-preprocessing-explorer.streamlit.app](https://cv-preprocessing-explorer.streamlit.app)

An interactive web app built with **Streamlit** and **OpenCV** for exploring computer vision preprocessing and augmentation techniques in real time.

## Features
- **CLAHE Contrast Enhancement:** Adjust clip limit and tile grid size in LAB color space.
- **Gaussian Blur:** Interactive odd-kernel smoothing for noise reduction experiments.
- **Tiling / Slicing Grid Overlay:** Visualize image tiling layouts commonly used in small-object detection workflows (e.g., YOLO tiled inference).

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack
- Python
- Streamlit
- OpenCV (`opencv-python-headless`)
- NumPy & Pillow
