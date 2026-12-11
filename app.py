"""
AI-Based Flood Detection Using Satellite Imagery
Final Year Project - Decision-Support Prototype
"""

import sys
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0, str(PROJECT_ROOT / "scripts")
)

from inference import (
    load_trained_model,
    load_normalisation_statistics,
    run_inference,
    export_segmentation
)

from prototype_visualisation import (
    create_visualisations
)


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Flood Detection",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# INTERFACE STYLING
# ---------------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            145deg,
            #F4F8FC 0%,
            #E8F1FA 55%,
            #F5FAFF 100%
        );
    }

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #FFFFFF,
            #E5EFF9
        );
        border-right: 1px solid #CCDDED;
    }

    /* Dashboard header */

    .prototype-header {
        position: relative;
        overflow: hidden;
        padding: 36px;
        border-radius: 24px;
        background: linear-gradient(
            120deg,
            #071D36,
            #104E82,
            #0089B8
        );
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 12px 30px
            rgba(15, 65, 110, 0.22);
    }

    .prototype-header::after {
        content: "";
        position: absolute;
        width: 280px;
        height: 280px;
        border-radius: 50%;
        right: -65px;
        top: -100px;
        border: 35px solid
            rgba(255, 255, 255, 0.08);
        pointer-events: none;
    }

    .prototype-header h1 {
        color: white;
        font-size: 44px;
        letter-spacing: -1.5px;
        margin: 0;
    }

    .prototype-header p {
        color: #D4EAFE;
        font-size: 16px;
        margin: 8px 0 18px 0;
    }

    .system-badge {
        display: inline-block;
        padding: 6px 14px;
        margin: 3px;
        border-radius: 20px;
        background: rgba(255,255,255,0.13);
        border: 1px solid
            rgba(255,255,255,0.25);
        color: white;
        font-size: 12px;
        letter-spacing: 0.6px;
    }

    /* Numerical metric cards */

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            #FFFFFF,
            #EAF4FF
        );
        border: 1px solid #C6DDF1;
        border-top: 4px solid #0089B8;
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 6px 18px
            rgba(15, 65, 110, 0.08);
    }

    [data-testid="stMetricValue"] {
        color: #075985;
        font-weight: 700;
    }

    /* Upload area */

    [data-testid="stFileUploaderDropzone"] {
        background: rgba(255,255,255,0.8);
        border: 2px dashed #8CB9DB;
        border-radius: 18px;
        padding: 25px;
    }

    /* Buttons */

    .stButton button,
    .stDownloadButton button {
        border-radius: 12px;
        font-weight: 600;
        padding: 10px 24px;
        transition: all 0.2s ease;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        box-shadow: 0 5px 15px
            rgba(0, 119, 182, 0.25);
        transform: translateY(-2px);
    }

    /* Satellite imagery */

    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid #C6DDF1;
        box-shadow: 0 6px 20px
            rgba(15, 65, 110, 0.10);
    }

    /* Section headings */

    h2, h3 {
        letter-spacing: -0.5px;
    }

    /* Processing workflow */

    .workflow {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        margin: 24px 0;
    }

    .workflow-card {
        flex: 1;
        min-width: 180px;
        background: rgba(255,255,255,0.8);
        border: 1px solid #C6DDF1;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 5px 15px
            rgba(15, 65, 110, 0.06);
    }

    .workflow-number {
        font-size: 32px;
        font-weight: 700;
        color: #0089B8;
    }

    .workflow-title {
        font-size: 18px;
        font-weight: 600;
        color: #142D4E;
    }

    .workflow-text {
        color: #56738E;
        font-size: 14px;
        margin-top: 8px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# LOAD MODEL AND STATISTICS
# ---------------------------------------------------------

@st.cache_resource
def initialise_model():

    model, epoch, validation_dice = (
        load_trained_model()
    )

    stats = load_normalisation_statistics()

    return model, stats, epoch, validation_dice


# ---------------------------------------------------------
# APPLICATION HEADER
# ---------------------------------------------------------

st.html("""
<div class="prototype-header">

    <div style="
        font-size:12px;
        letter-spacing:3px;
        color:#9FDCFF;
        margin-bottom:10px;
    ">
        INTELLIGENT GEOSPATIAL ANALYSIS
    </div>

    <h1>FloodScope AI</h1>

    <p>
        Satellite-Based Water Segmentation
        &amp; Decision Support
    </p>

    <span class="system-badge">SENTINEL-1 SAR</span>
    <span class="system-badge">U-NET RESNET50</span>
    <span class="system-badge">LOCAL CPU INFERENCE</span>

</div>
""")

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.header("System Information")

    st.success("U-Net | ResNet50")

    st.write("**Selected checkpoint:** Epoch 9")
    st.write("**Processing device:** CPU")
    st.write("**Input channels:** VV and VH")
    st.write("**Input dimensions:** 512 × 512")
    st.write("**Output classes:** Water / Non-water")

    st.divider()

    st.subheader("Instructions")

    st.markdown(
        """
        1. Upload a Sentinel-1 GeoTIFF.
        2. Select Run Analysis.
        3. Review the segmentation results.
        4. Download the predicted water mask.
        """
    )

    st.divider()

    st.subheader("Supported Input")

    st.caption(
        "Preprocessed Sentinel-1 imagery in decibels, "
        "with VV followed by VH, consistent with the "
        "Sen1Floods11 training dataset."
    )

    st.divider()

    st.caption(
        "Academic proof-of-concept prototype. "
        "Not intended for operational emergency response."
    )


# ---------------------------------------------------------
# MODEL INITIALISATION
# ---------------------------------------------------------

try:

    with st.spinner("Initialising trained U-Net model..."):

        model, stats, epoch, validation_dice = (
            initialise_model()
        )

except Exception as error:

    st.error(f"Model initialisation failed: {error}")
    st.stop()


# ---------------------------------------------------------
# IMAGE UPLOAD
# ---------------------------------------------------------

st.subheader("1. Upload Satellite Imagery")

uploaded_file = st.file_uploader(
    "Select a Sentinel-1 GeoTIFF image",
    type=["tif", "tiff"],
    accept_multiple_files=False
)

if uploaded_file is None:

    st.session_state.pop("analysis", None)

    st.html("""
    <div class="workflow">

        <div class="workflow-card">
            <div class="workflow-number">01</div>
            <div class="workflow-title">Upload</div>
            <div class="workflow-text">
                Select a supported Sentinel-1 GeoTIFF image.
            </div>
        </div>

        <div class="workflow-card">
            <div class="workflow-number">02</div>
            <div class="workflow-title">Analyse</div>
            <div class="workflow-text">
                Process imagery using the trained U-Net model.
            </div>
        </div>

        <div class="workflow-card">
            <div class="workflow-number">03</div>
            <div class="workflow-title">Visualise</div>
            <div class="workflow-text">
                Explore water predictions and segmentation overlays.
            </div>
        </div>

        <div class="workflow-card">
            <div class="workflow-number">04</div>
            <div class="workflow-title">Export</div>
            <div class="workflow-text">
                Download the georeferenced water mask.
            </div>
        </div>

    </div>
    """)

    st.info(
        "Ready for analysis. Upload a Sentinel-1 "
        "GeoTIFF image to get started."
    )

    st.stop()


file_bytes = uploaded_file.getvalue()

file_id = hashlib.sha256(file_bytes).hexdigest()


# Clear previous results when a different image is uploaded
previous_analysis = st.session_state.get("analysis")

if (
    previous_analysis is not None
    and previous_analysis["file_id"] != file_id
):

    st.session_state.pop("analysis", None)


# ---------------------------------------------------------
# RUN MODEL INFERENCE
# ---------------------------------------------------------

if st.button(
    "Run Analysis",
    type="primary"
):

    st.session_state.pop("analysis", None)

    try:

        with st.spinner(
            "Processing imagery and generating predictions..."
        ):

            result = run_inference(
                BytesIO(file_bytes),
                model,
                stats
            )

            if result["profile"]["driver"] != "GTiff":
                raise ValueError(
                    "The uploaded image must be a GeoTIFF."
                )

            if result["profile"]["crs"] is None:
                raise ValueError(
                    "The image has no coordinate reference system."
                )

            original, mask, overlay = (
                create_visualisations(result)
            )

            geotiff_bytes = export_segmentation(result)

            st.session_state["analysis"] = {
                "file_id": file_id,
                "result": result,
                "original": original,
                "mask": mask,
                "overlay": overlay,
                "geotiff_bytes": geotiff_bytes
            }

    except Exception as error:

        st.error(f"Unable to process image: {error}")


# ---------------------------------------------------------
# DISPLAY ANALYSIS RESULTS
# ---------------------------------------------------------

analysis = st.session_state.get("analysis")

if analysis is None:
    st.stop()


result = analysis["result"]
coverage = result["coverage"]

st.success("Satellite imagery analysis completed successfully.")

st.divider()

st.subheader("2. Analysis Summary")


# Performance indicators
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Predicted Water Coverage",
    f"{coverage['water_percentage']:.2f}%"
)

col2.metric(
    "Predicted Water Pixels",
    f"{coverage['water_pixels']:,}"
)

col3.metric(
    "Valid Input Pixels",
    f"{coverage['valid_pixels']:,}"
)

col4.metric(
    "Model Inference Time",
    f"{result['inference_time']:.3f} s"
)


# ---------------------------------------------------------
# SEGMENTATION VISUALISATION
# ---------------------------------------------------------

st.divider()

st.subheader("3. Segmentation Results")

original = analysis["original"]
mask = analysis["mask"]
overlay = analysis["overlay"]

# Convert the class mask into RGB colours
palette = np.array(
    [
        [255, 255, 255],
        [21, 101, 192],
        [189, 189, 189]
    ],
    dtype=np.uint8
)

mask_rgb = palette[mask]

original_uint8 = (
    np.clip(original, 0, 1) * 255
).astype(np.uint8)

overlay_uint8 = (
    np.clip(overlay, 0, 1) * 255
).astype(np.uint8)


image_col1, image_col2, image_col3 = st.columns(3)

with image_col1:

    st.markdown("**Sentinel-1 VV Imagery**")

    st.image(
        original_uint8,
        width="stretch"
    )

    st.caption("Original radar imagery")

with image_col2:

    st.markdown("**Predicted Water Mask**")

    st.image(
        mask_rgb,
        width="stretch"
    )

    st.caption("Pixel-level U-Net predictions")

with image_col3:

    st.markdown("**Segmentation Overlay**")

    st.image(
        overlay_uint8,
        width="stretch"
    )

    st.caption("Predictions overlaid on SAR imagery")


st.markdown(
    """
    <span style="color:#1565C0;">■</span> Predicted water
    &nbsp;&nbsp;&nbsp;
    <span style="color:#808080;">□</span> Non-water
    &nbsp;&nbsp;&nbsp;
    <span style="color:#BDBDBD;">■</span> Invalid pixels
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# EXPORT RESULTS
# ---------------------------------------------------------

st.divider()

st.subheader("4. Export Segmentation Results")

output_filename = (
    Path(uploaded_file.name).stem
    + "_water_mask.tif"
)

st.download_button(
    label="Download Water Mask (GeoTIFF)",
    data=analysis["geotiff_bytes"],
    file_name=output_filename,
    mime="image/tiff",
    type="primary"
)

st.caption(
    "The exported mask retains the original spatial "
    "reference and pixel dimensions."
)


# ---------------------------------------------------------
# LIMITATIONS
# ---------------------------------------------------------

st.warning(
    "Predicted water regions may include permanent water "
    "bodies. Results should not be interpreted as confirmed "
    "newly flooded areas."
)

st.caption(
    "AI-Based Flood Detection Using Satellite Imagery "
    "| Final Year Engineering Project"
)