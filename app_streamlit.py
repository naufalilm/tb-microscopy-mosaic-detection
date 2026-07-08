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
def load_yolo_model(model_path='models/best_afb_yolov8s_v3.pt'):
    """Load trained YOLO model"""
    from ultralytics import YOLO
    if Path(model_path).exists():
        return YOLO(model_path)
    return None


# ============================================================
# CORE FUNCTIONS (Detection logic - DO NOT MODIFY)
# ============================================================

def detect_afb(model, image, conf_threshold=0.25, iou=0.7, imgsz=640, max_det=3000):
    """Detect AFB bacteria in image using YOLO.

    Parameters (conf/iou/imgsz) default to YOLO's standard behavior so results
    are unchanged unless explicitly overridden. max_det raised so dense tiles
    (>300 bacteria) are not truncated by YOLO's default limit of 300.
    """
    results = model.predict(image, conf=conf_threshold, iou=iou, imgsz=imgsz,
                            max_det=max_det, verbose=False)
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


def detect_per_tile(model, uploaded_files, conf_threshold=0.25, iou=0.7,
                    imgsz=640, max_det=3000):
    """Detect AFB per tile and collect results"""
    all_crops = []
    total_detections = 0
    tiles_with_afb = 0
    tiles_without_afb = 0
    annotated_tiles = []
    detections_per_tile = []  # Track count per tile

    for uploaded_file in uploaded_files:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        uploaded_file.seek(0)

        # Detect (YOLO expects BGR)
        result = detect_afb(model, img, conf_threshold, iou, imgsz, max_det)
        n_det = len(result.boxes)
        total_detections += n_det
        detections_per_tile.append(n_det)

        # Convert to RGB for display
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if n_det > 0:
            tiles_with_afb += 1
            crops = crop_detections(img_rgb, result.boxes)
            all_crops.extend(crops)
        else:
            tiles_without_afb += 1

        # Annotated image with RED bounding boxes
        annotated = img.copy()  # BGR format
        # Scale line thickness & font based on image size (microscopy tiles are large)
        h, w = annotated.shape[:2]
        scale = max(h, w) / 1000.0
        thickness = max(2, int(round(2 * scale)))
        font_scale = max(0.6, 0.7 * scale)
        font_thickness = max(1, int(round(1.5 * scale)))
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf[0].cpu().numpy()
            # Draw RED bounding box (BGR format: 0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), thickness)
            # Add confidence label
            label = f"AFB {conf:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            ly = max(y1, label_h + baseline + 2)
            cv2.rectangle(annotated, (x1, ly - label_h - baseline - 2),
                          (x1 + label_w, ly), (0, 0, 255), -1)
            cv2.putText(annotated, label, (x1, ly - baseline),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        annotated_tiles.append(annotated)

    return {
        'total_detections': total_detections,
        'tiles_with_afb': tiles_with_afb,
        'tiles_without_afb': tiles_without_afb,
        'crops': all_crops,
        'annotated_tiles': annotated_tiles,
        'detections_per_tile': detections_per_tile
    }


def create_annotated_mosaic(annotated_tiles):
    """Create mosaic from annotated tiles (with bounding boxes drawn)"""
    if not annotated_tiles:
        return None

    n_tiles = len(annotated_tiles)
    tile_h, tile_w = annotated_tiles[0].shape[:2]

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
        img = annotated_tiles[idx]
        if img.shape[:2] != (tile_h, tile_w):
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        y_start = r * tile_h
        x_start = c * tile_w
        mosaic[y_start:y_start + tile_h, x_start:x_start + tile_w] = img

    return mosaic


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
            st.code("Place best_afb_yolov8s_v3.pt in models/")

        st.divider()

        # Detection parameters (opsional — default = perilaku standar)
        st.subheader("Detection Settings")
        with st.expander("Advanced parameters", expanded=False):
            st.caption("Biarkan default untuk hasil standar. Ubah untuk sampel padat.")
            conf = st.slider(
                "Confidence (conf)", min_value=0.05, max_value=0.95,
                value=0.25, step=0.05,
                help="Ambang keyakinan. Turunkan untuk menangkap lebih banyak (risiko false positive)."
            )
            iou = st.slider(
                "IoU (NMS)", min_value=0.30, max_value=0.95,
                value=0.70, step=0.05,
                help="Toleransi overlap. Naikkan agar bakteri rapat tidak saling dibuang."
            )
            imgsz = st.select_slider(
                "Image size (imgsz)", options=[640, 960, 1280, 1920],
                value=640,
                help="Resolusi inferensi. Naikkan untuk objek kecil (lebih lambat)."
            )

        st.divider()

        # How to use
        st.subheader("How to Use")
        st.markdown("""
        1. Upload tile images
        2. Click **Start Detection**
        3. View results & download crops
        """)

        st.divider()
        st.caption("© 2026 TB Detection System")

    params = {"conf": conf, "iou": iou, "imgsz": imgsz}
    return model, params


def render_upload_section():
    """Render the file upload area (upload files only)"""
    st.header("📤 Upload Microscopy Tiles")
    st.write("Upload tile images from a single microscopy sample for AFB detection.")

    uploaded_files = st.file_uploader(
        "Select tile images",
        type=['jpg', 'jpeg', 'png'],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"uploader_{st.session_state.get('uploader_key', 0)}"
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


def downscale_for_display(img, max_width=2000, max_pixels=170_000_000):
    """Downscale gambar besar agar aman ditampilkan di Streamlit.

    Mosaic dari banyak tile (>20) bisa melebihi batas piksel PIL
    (~178 juta px / decompression bomb). Resize agar lebar <= max_width
    dan total piksel <= max_pixels, menjaga rasio aspek.
    """
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    scale = 1.0
    # Batasi berdasarkan lebar maksimum
    if w > max_width:
        scale = max_width / float(w)
    # Batasi juga berdasarkan total piksel
    if (w * scale) * (h * scale) > max_pixels:
        scale = min(scale, (max_pixels / float(w * h)) ** 0.5)
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img


def enlarge_crop(crop, target=256):
    """Upscale a small AFB crop for clearer display.

    Small crops (often < 80px) look blurry when stretched to column width by
    the browser. We upscale server-side with INTER_CUBIC for sharper edges,
    keeping aspect ratio. Larger crops are returned as-is.
    """
    if crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    longest = max(h, w)
    if longest >= target:
        return crop
    scale = target / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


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
    col1, col2, col3 = st.columns(3)
    col1.metric("Total AFB", total_det)
    col2.metric("Positive Tiles", f"{tiles_pos}/{total_tiles}")
    col3.metric("Negative Tiles", f"{tiles_neg}/{total_tiles}")

    st.divider()

    # ============================================================
    # DISTRIBUTION (di atas)
    # ============================================================
    st.subheader("Distribution")
    import matplotlib.pyplot as plt

    per_tile = results.get('detections_per_tile', [])

    dist_left, dist_right = st.columns(2)

    with dist_left:
        # Pie chart: proporsi tile dengan/tanpa AFB
        fig, ax = plt.subplots(figsize=(5, 4))
        if tiles_pos > 0 or tiles_neg > 0:
            colors = ['#dc3545', '#198754']
            ax.pie([tiles_pos, tiles_neg],
                   labels=['With AFB', 'Without AFB'],
                   autopct='%1.0f%%',
                   colors=colors,
                   startangle=90,
                   textprops={'fontsize': 11})
        ax.set_title('Tile Distribution', fontsize=12, fontweight='bold')
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with dist_right:
        # Bar chart: jumlah AFB terdeteksi per tile (FoV)
        if per_tile:
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            x = list(range(1, len(per_tile) + 1))
            bar_colors = ['#dc3545' if c > 0 else '#adb5bd' for c in per_tile]
            bars = ax2.bar(x, per_tile, color=bar_colors)
            # Label angka di atas setiap bar
            for bar, val in zip(bars, per_tile):
                if val > 0:
                    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                             str(val), ha='center', va='bottom', fontsize=7,
                             fontweight='bold', color='#333333')
            ax2.set_xlabel('Tile (Field of View)', fontsize=10)
            ax2.set_ylabel('AFB count', fontsize=10)
            ax2.set_title('AFB Detected per Tile', fontsize=12, fontweight='bold')
            ax2.set_xticks(x)
            ax2.tick_params(axis='x', labelsize=8)
            ax2.grid(axis='y', alpha=0.3)
            # Tambah margin atas agar label tidak terpotong
            ymax = max(per_tile) if per_tile else 1
            ax2.set_ylim(0, ymax * 1.15)
            st.pyplot(fig2, use_container_width=True)
            plt.close()

    st.divider()

    # ============================================================
    # AFB DETECTION
    # ============================================================
    st.markdown("### 🔬 AFB Detection")

    # Detection per tile — paginated gallery
    st.subheader("Detection Per Tile")
    annotated = results['annotated_tiles']
    total_annot = len(annotated)

    # Pagination controls
    tctrl_left, _, tctrl_right = st.columns([2, 4, 3])
    with tctrl_left:
        tiles_per_page = st.selectbox(
            "Images per page", options=[10, 20, 50, 100],
            index=0, key="tiles_per_page"
        )
    t_pages = max(1, math.ceil(total_annot / tiles_per_page))
    t_page = st.session_state.get("tiles_page", 1)
    t_page = min(max(1, t_page), t_pages)

    with tctrl_right:
        tnav_prev, tnav_info, tnav_next = st.columns([1, 3, 1])
        with tnav_prev:
            st.write("")
            if st.button("◀", key="tiles_prev", use_container_width=True,
                         disabled=t_page <= 1):
                t_page -= 1
        with tnav_next:
            st.write("")
            if st.button("▶", key="tiles_next", use_container_width=True,
                         disabled=t_page >= t_pages):
                t_page += 1
        t_start = (t_page - 1) * tiles_per_page
        t_end = min(t_start + tiles_per_page, total_annot)
        with tnav_info:
            st.write("")
            st.markdown(
                f"<div style='text-align:center;padding-top:6px;'>"
                f"{t_start + 1}-{t_end} of {total_annot}</div>",
                unsafe_allow_html=True
            )
    st.session_state["tiles_page"] = t_page

    t_start = (t_page - 1) * tiles_per_page
    t_end = min(t_start + tiles_per_page, total_annot)
    cols = st.columns(5)
    for idx, i in enumerate(range(t_start, t_end)):
        with cols[idx % 5]:
            st.image(annotated[i], caption=f"Tile {i+1}", use_container_width=True)

    st.divider()

    # Cropped bacteria — paginated gallery
    if crops:
        total_crops = len(crops)
        st.subheader(f"Detected AFB Bacteria ({total_crops} total)")
        st.caption("Crops are enlarged for visibility.")

        # Pagination controls
        ctrl_left, _, ctrl_right = st.columns([2, 4, 3])
        with ctrl_left:
            per_page = st.selectbox(
                "Images per page", options=[10, 20, 50, 100],
                index=0, key="crops_per_page"
            )
        n_pages = max(1, math.ceil(total_crops / per_page))
        page = st.session_state.get("crops_page", 1)
        page = min(max(1, page), n_pages)

        with ctrl_right:
            nav_prev, nav_info, nav_next = st.columns([1, 3, 1])
            with nav_prev:
                st.write("")
                if st.button("◀", key="crops_prev", use_container_width=True,
                             disabled=page <= 1):
                    page -= 1
            with nav_next:
                st.write("")
                if st.button("▶", key="crops_next", use_container_width=True,
                             disabled=page >= n_pages):
                    page += 1
            start = (page - 1) * per_page
            end = min(start + per_page, total_crops)
            with nav_info:
                st.write("")
                st.markdown(
                    f"<div style='text-align:center;padding-top:6px;'>"
                    f"{start + 1}-{end} of {total_crops}</div>",
                    unsafe_allow_html=True
                )
        st.session_state["crops_page"] = page

        start = (page - 1) * per_page
        end = min(start + per_page, total_crops)
        cols = st.columns(5)
        for idx, i in enumerate(range(start, end)):
            with cols[idx % 5]:
                st.image(enlarge_crop(crops[i]), caption=f"AFB {i+1}",
                         use_container_width=True)

        st.divider()

    # ============================================================
    # DETECTION MOSAIC (di bawah)
    # ============================================================
    st.markdown("### 🧩 Detection Mosaic")
    st.caption("Mosaic with red bounding boxes showing detected AFB bacteria")
    annotated_mosaic = create_annotated_mosaic(results['annotated_tiles'])
    if annotated_mosaic is not None:
        # Downscale untuk display: mosaic >20 tile bisa sangat besar dan melebihi
        # batas piksel PIL (decompression bomb). Resize aman untuk ditampilkan.
        display_mosaic = downscale_for_display(annotated_mosaic, max_width=2000)
        # Tampilkan lebih kecil & terpusat agar responsif di layar sempit
        mcol_l, mcol_c, mcol_r = st.columns([1, 2, 1])
        with mcol_c:
            st.image(display_mosaic, use_container_width=True)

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
    model, params = render_sidebar()

    # Main content
    uploaded_files = render_upload_section()

    # Action buttons row
    col_detect, col_reset = st.columns([4, 1])

    with col_detect:
        start_detection = st.button(
            "🔍 Start Detection",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files
        )

    with col_reset:
        if st.button("🗑️ Reset", use_container_width=True,
                     help="Clear current results and uploaded files to detect a different folder"):
            st.session_state.pop('results', None)
            st.session_state.pop('mosaic', None)
            # Bump uploader key to force the file_uploader widget to reset
            st.session_state['uploader_key'] = st.session_state.get('uploader_key', 0) + 1
            st.rerun()

    if uploaded_files and start_detection:
        if model is None:
            st.error("Model not loaded. Please check models/ folder.")
            return

        # Clear previous results before running new detection
        st.session_state.pop('results', None)
        st.session_state.pop('mosaic', None)

        with st.spinner("Processing..."):
            progress = st.progress(0, text="Creating mosaic...")
            mosaic = create_mosaic(uploaded_files)
            progress.progress(30, text="Detecting AFB bacteria...")

            for f in uploaded_files:
                f.seek(0)

            results = detect_per_tile(
                model, uploaded_files,
                conf_threshold=params["conf"],
                iou=params["iou"],
                imgsz=params["imgsz"],
            )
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
