"""
TB Detection System - Streamlit Web Application
Upload tiles → Mosaic → YOLO Detection → Results
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import time
import io
import zipfile
import math

# Page config
st.set_page_config(
    page_title="TB Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .stMetric { background-color: #f8f9fa; padding: 1rem; border-radius: 8px; }
    .positive-box {
        background-color: #fff3cd;
        border: 2px solid #ffc107;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .negative-box {
        background-color: #d1e7dd;
        border: 2px solid #198754;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_yolo_model(model_path='models/best_afb_yolov8.pt'):
    """Load trained YOLO model"""
    from ultralytics import YOLO
    if Path(model_path).exists():
        return YOLO(model_path)
    return None


# ============================================================
# CORE FUNCTIONS (Detection logic - DO NOT MODIFY)
# ============================================================

def detect_afb(model, image, conf_threshold=0.25):
    """Detect AFB bacteria in image using YOLO"""
    results = model.predict(image, conf=conf_threshold, verbose=False)
    return results[0]


def crop_detections(image_rgb, boxes):
    """Crop each detected bacteria from image"""
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        crop = image_rgb[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append(crop)
    return crops


def create_mosaic(uploaded_files):
    """Create mosaic from uploaded tiles (RAW grid placement)"""
    images = []
    for uploaded_file in uploaded_files:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)
        uploaded_file.seek(0)

    if not images:
        return None

    n_tiles = len(images)
    tile_h, tile_w = images[0].shape[:2]

    grid_configs = [(4, 5), (5, 4), (3, 5), (5, 3), (4, 4), (3, 4), (4, 3)]
    n_rows, n_cols = None, None
    for r, c in grid_configs:
        if r * c == n_tiles:
            n_rows, n_cols = r, c
            break

    if n_rows is None:
        n_cols = int(math.ceil(math.sqrt(n_tiles)))
        n_rows = int(math.ceil(n_tiles / n_cols))

    canvas_h = tile_h * n_rows
    canvas_w = tile_w * n_cols
    mosaic = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    for idx in range(min(n_tiles, n_rows * n_cols)):
        r = idx // n_cols
        c = idx % n_cols
        img = images[idx]
        if img.shape[:2] != (tile_h, tile_w):
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        y_start = r * tile_h
        x_start = c * tile_w
        mosaic[y_start:y_start + tile_h, x_start:x_start + tile_w] = img

    return mosaic


def detect_per_tile(model, uploaded_files, conf_threshold=0.25):
    """Detect AFB per tile and collect results"""
    all_crops = []
    total_detections = 0
    tiles_with_afb = 0
    tiles_without_afb = 0
    annotated_tiles = []

    for uploaded_file in uploaded_files:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        uploaded_file.seek(0)

        # Detect (YOLO expects BGR)
        result = detect_afb(model, img, conf_threshold)
        n_det = len(result.boxes)
        total_detections += n_det

        # Convert to RGB for display
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if n_det > 0:
            tiles_with_afb += 1
            crops = crop_detections(img_rgb, result.boxes)
            all_crops.extend(crops)
        else:
            tiles_without_afb += 1

        # Annotated image (plot returns BGR)
        annotated = result.plot()
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        annotated_tiles.append(annotated)

    return {
        'total_detections': total_detections,
        'tiles_with_afb': tiles_with_afb,
        'tiles_without_afb': tiles_without_afb,
        'crops': all_crops,
        'annotated_tiles': annotated_tiles
    }


# ============================================================
# UI COMPONENTS
# ============================================================

def render_sidebar():
    """Render sidebar with model info and instructions"""
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/microscope.png", width=60)
        st.title("TB Detection")
        st.caption("Automated AFB Detection System")

        st.divider()

        # Model status
        model = load_yolo_model()
        if model is not None:
            st.success("✓ Model Ready", icon="🤖")
            st.info("**Model:** YOLOv8s\n\n**Class:** AFB (Acid-Fast Bacilli)")
        else:
            st.error("✗ Model Not Found", icon="⚠️")
            st.code("Place best_afb_yolov8.pt in models/")

        st.divider()

        # How to use
        st.subheader("How to Use")
        st.markdown("""
        1. Upload 15-20 microscopy tiles
        2. Click **Start Detection**
        3. View results & download crops
        """)

        st.divider()
        st.caption("© 2026 TB Detection System")

    return model


def render_upload_section():
    """Render the file upload area"""
    st.header("📤 Upload Microscopy Tiles")
    st.write("Upload tile images from a single microscopy sample for AFB detection.")

    uploaded_files = st.file_uploader(
        "Select tile images",
        type=['jpg', 'jpeg', 'png'],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        st.success(f"**{len(uploaded_files)} files** uploaded successfully")

        with st.expander("Preview Tiles", expanded=False):
            cols = st.columns(5)
            for i, f in enumerate(uploaded_files[:10]):
                with cols[i % 5]:
                    from PIL import Image
                    img = Image.open(f)
                    st.image(img, caption=f"Tile {i+1}", use_container_width=True)
                    f.seek(0)
            if len(uploaded_files) > 10:
                st.caption(f"... and {len(uploaded_files) - 10} more tiles")

    return uploaded_files


def render_results(results, mosaic):
    """Render detection results"""
    total_det = results['total_detections']
    tiles_pos = results['tiles_with_afb']
    tiles_neg = results['tiles_without_afb']
    total_tiles = tiles_pos + tiles_neg
    crops = results['crops']

    classification = "POSITIVE" if total_det > 0 else "NEGATIVE"

    # Classification result
    st.header("Results")

    if classification == "POSITIVE":
        st.markdown(f"""
        <div class="positive-box">
            <h2>⚠️ POSITIVE</h2>
            <p style="font-size: 1.1rem;">{total_det} AFB bacteria detected in {tiles_pos} tiles</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="negative-box">
            <h2>✅ NEGATIVE</h2>
            <p style="font-size: 1.1rem;">No AFB bacteria detected</p>
        </div>
        """, unsafe_allow_html=True)

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total AFB", total_det)
    col2.metric("Positive Tiles", f"{tiles_pos}/{total_tiles}")
    col3.metric("Negative Tiles", f"{tiles_neg}/{total_tiles}")
    col4.metric("Detection Rate", f"{tiles_pos/total_tiles*100:.0f}%" if total_tiles > 0 else "0%")

    st.divider()

    # Two columns: Pie chart + Mosaic
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Distribution")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 4))
        if tiles_pos > 0 or tiles_neg > 0:
            colors = ['#dc3545', '#198754']
            ax.pie([tiles_pos, tiles_neg],
                   labels=['With AFB', 'Without AFB'],
                   autopct='%1.0f%%',
                   colors=colors,
                   startangle=90,
                   textprops={'fontsize': 11})
        ax.set_title('Tile Distribution', fontsize=12, fontweight='bold')
        st.pyplot(fig)
        plt.close()

    with col_right:
        st.subheader("Mosaic Overview")
        if mosaic is not None:
            st.image(mosaic, use_container_width=True)

    st.divider()

    # Detection per tile
    st.subheader("Detection Per Tile")
    annotated = results['annotated_tiles']
    n_show = min(10, len(annotated))
    cols = st.columns(5)
    for i in range(n_show):
        with cols[i % 5]:
            st.image(annotated[i], caption=f"Tile {i+1}", use_container_width=True)
    if len(annotated) > 10:
        st.caption(f"Showing 10 of {len(annotated)} tiles")

    st.divider()

    # Cropped bacteria
    if crops:
        st.subheader(f"Detected AFB Bacteria ({len(crops)} total)")
        n_crop_show = min(10, len(crops))
        cols = st.columns(min(5, n_crop_show))
        for i in range(n_crop_show):
            with cols[i % 5]:
                st.image(crops[i], caption=f"AFB {i+1}", use_container_width=True)
        if len(crops) > 10:
            st.caption(f"... and {len(crops) - 10} more bacteria")

        st.divider()

    # Downloads
    st.subheader("Downloads")
    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        if crops:
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                for i, crop in enumerate(crops):
                    crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                    _, buffer = cv2.imencode('.jpg', crop_bgr)
                    zf.writestr(f"afb_crop_{i+1:03d}.jpg", buffer.tobytes())
            st.download_button(
                label=f"📥 Download {len(crops)} AFB Crops (ZIP)",
                data=zip_buffer.getvalue(),
                file_name="afb_crops.zip",
                mime="application/zip"
            )

    with col_dl2:
        report = f"""TB DETECTION REPORT
{'='*50}

RESULT: {classification}
Total AFB Detected: {total_det}
Tiles with AFB: {tiles_pos}/{total_tiles}
Tiles without AFB: {tiles_neg}/{total_tiles}
Detection Rate: {tiles_pos/total_tiles*100:.1f}%

Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}

{'='*50}
Note: Automated analysis. Confirm with manual review.
"""
        st.download_button(
            label="📥 Download Report (TXT)",
            data=report,
            file_name=f"tb_report_{classification.lower()}.txt",
            mime="text/plain"
        )


# ============================================================
# MAIN APP
# ============================================================

def main():
    model = render_sidebar()

    # Main content
    uploaded_files = render_upload_section()

    if uploaded_files:
        if st.button("🔍 Start Detection", type="primary", use_container_width=True):
            if model is None:
                st.error("Model not loaded. Please check models/ folder.")
                return

            with st.spinner("Processing..."):
                progress = st.progress(0, text="Creating mosaic...")
                mosaic = create_mosaic(uploaded_files)
                progress.progress(30, text="Detecting AFB bacteria...")

                for f in uploaded_files:
                    f.seek(0)

                results = detect_per_tile(model, uploaded_files, 0.25)
                progress.progress(90, text="Generating results...")

                st.session_state['results'] = results
                st.session_state['mosaic'] = mosaic
                progress.progress(100, text="Done!")
                time.sleep(0.5)
                progress.empty()

    # Display results from session state
    if 'results' in st.session_state and 'mosaic' in st.session_state:
        st.divider()
        render_results(st.session_state['results'], st.session_state['mosaic'])


if __name__ == "__main__":
    main()
