import streamlit as st
import os
from PIL import Image
import requests
from ultralytics import YOLO
import cv2
import tempfile
import numpy as np
from datetime import datetime
import time

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="PPE Safety Compliance Detector",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- STYLING ---
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #2c3e50;
        margin-bottom: 30px;
    }
    .compliance-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        font-size: 18px;
        font-weight: bold;
    }
    .compliant {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #28a745;
    }
    .violation {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #f5c6cb;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

# --- CONFIGURATION ---
MODEL_WEIGHTS_PATH = 'best.pt'

# All available PPE items that the model can detect
AVAILABLE_PPE_ITEMS = {
    'Hardhat': 'NO-Hardhat',
    'Safety Vest': 'NO-Safety Vest',
    'Mask': 'NO-Mask',
    'Gloves': 'NO-Gloves',
    'Safety Shoes': 'NO-Safety Shoes',
    'Goggles': 'NO-Goggles',
}

DEFAULT_CONF_THRESHOLD = 0.2
WEBHOOK_URL = "https://hook.eu2.make.com/7zfi7nknm8e4v8836k2obp6jksrlmkqq"

# --- INITIALIZE SESSION STATE ---
if 'stop_camera' not in st.session_state:
    st.session_state.stop_camera = False
if 'selected_ppe' not in st.session_state:
    st.session_state.selected_ppe = list(AVAILABLE_PPE_ITEMS.keys())


# --- FUNCTIONS ---

def analyze_ppe_compliance(results, compliance_map):
    """Analyzes YOLO results for safety compliance violations."""
    compliance_status = "COMPLIANT: No immediate PPE violations detected among visible personnel."
    violations = []

    if not results or not results[0].boxes:
        return compliance_status, violations

    class_names_map = results[0].names

    for *box, conf, cls_id in results[0].boxes.data.tolist():
        class_name = class_names_map[int(cls_id)]

        if class_name in compliance_map.values():
            required_item = next(
                (item for item, violation in compliance_map.items() if violation == class_name),
                class_name
            )
            violation_description = f"Missing {required_item} ({class_name.replace('-', ' ').title()})"
            violations.append(violation_description)

    violations = list(set(violations))

    if violations:
        compliance_status = "VIOLATION DETECTED"
        return compliance_status, violations

    return compliance_status, []


def trigger_webhook(violations):
    """Triggers the Make.com webhook when violations are detected."""
    try:
        payload = {
            "status": "violation_detected",
            "violations": violations,
            "timestamp": str(datetime.now())
        }
        response = requests.post(WEBHOOK_URL, json=payload, timeout=10)
        if response.status_code == 200:
            return True, "Automation triggered successfully"
        else:
            return False, f"Webhook failed with status {response.status_code}"
    except Exception as e:
        return False, f"Error triggering webhook: {str(e)}"


def load_model():
    """Loads the YOLO model."""
    if not os.path.exists(MODEL_WEIGHTS_PATH):
        return None, f"ERROR: Model file '{MODEL_WEIGHTS_PATH}' not found."
    try:
        model = YOLO(MODEL_WEIGHTS_PATH)
        return model, None
    except Exception as e:
        return None, f"Error loading model: {str(e)}"


def process_image(model, image):
    """Processes a single image."""
    results = model(image, conf=DEFAULT_CONF_THRESHOLD)
    return results


def process_video(model, video_path, progress_placeholder):
    """Processes video file frame by frame and creates annotated output video."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Create output video file
    output_path = 'output_video.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    violation_frames = []

    # Process every Nth frame for violation detection
    frame_skip = max(1, fps // 2)  # Check 2 frames per second for violations

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection on every frame for video output
        results = model(frame, conf=DEFAULT_CONF_THRESHOLD)
        annotated_frame = results[0].plot()

        # Write annotated frame to output video
        out.write(annotated_frame)

        # Check for violations on selected frames
        if frame_count % frame_skip == 0:
            compliance_status, violations = analyze_ppe_compliance(results, COMPLIANCE_CLASSES)

            if "VIOLATION" in compliance_status:
                # Convert to RGB for displaying in Streamlit
                display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                violation_frames.append({
                    'frame': frame_count,
                    'time': frame_count / fps,
                    'violations': violations,
                    'annotated_frame': display_frame
                })

        frame_count += 1
        progress = int((frame_count / total_frames) * 100)
        progress_placeholder.progress(progress)

    cap.release()
    out.release()

    return output_path, violation_frames


def process_webcam(model, frame_placeholder, status_placeholder):
    """Processes webcam feed in real-time."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        status_placeholder.error("❌ Could not access webcam")
        return

    status_placeholder.info("📹 Webcam active - Press 'Stop Camera' to end")

    while not st.session_state.stop_camera:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        results = model(frame, conf=DEFAULT_CONF_THRESHOLD)
        compliance_status, violations = analyze_ppe_compliance(results, COMPLIANCE_CLASSES)

        # Draw results on frame
        annotated_frame = results[0].plot()

        # Convert BGR to RGB
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        # Display frame
        frame_placeholder.image(annotated_frame, channels="RGB", use_column_width=True)

        # Display status
        if "VIOLATION" in compliance_status:
            status_placeholder.error(f"⚠️ {compliance_status}")
            for v in violations:
                status_placeholder.warning(f"• {v}")
            # Trigger webhook
            trigger_webhook(violations)
        else:
            status_placeholder.success("✅ All personnel compliant")

        time.sleep(0.1)  # Small delay to prevent overwhelming

    cap.release()
    st.session_state.stop_camera = False


def process_stream(model, stream_url, frame_placeholder, status_placeholder):
    """Processes live stream from URL."""
    cap = cv2.VideoCapture(stream_url)

    if not cap.isOpened():
        status_placeholder.error("❌ Could not connect to stream. Check URL.")
        return

    status_placeholder.info("📡 Stream connected - Press 'Stop Stream' to end")

    while not st.session_state.stop_camera:
        ret, frame = cap.read()
        if not ret:
            status_placeholder.warning("⚠️ Stream interrupted")
            time.sleep(1)
            continue

        # Run detection
        results = model(frame, conf=DEFAULT_CONF_THRESHOLD)
        compliance_status, violations = analyze_ppe_compliance(results, COMPLIANCE_CLASSES)

        # Draw results on frame
        annotated_frame = results[0].plot()
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        # Display
        frame_placeholder.image(annotated_frame, channels="RGB", use_column_width=True)

        if "VIOLATION" in compliance_status:
            status_placeholder.error(f"⚠️ {compliance_status}")
            for v in violations:
                status_placeholder.warning(f"• {v}")
            trigger_webhook(violations)
        else:
            status_placeholder.success("✅ All personnel compliant")

        time.sleep(0.1)

    cap.release()
    st.session_state.stop_camera = False


# --- MAIN APPLICATION ---

# Header
st.markdown("""
    <div class="main-header">
        <h1>🦺 PPE Safety Compliance Detector</h1>
        <p>Multi-mode detection: Image, Video, Webcam & Live Stream</p>
    </div>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("ℹ️ Information")
    st.write("**Available PPE Items:**")
    st.write("- 🧢 Hard Hat")
    st.write("- 🦺 Safety Vest")
    st.write("- 😷 Mask")
    st.write("- 🧤 Gloves")
    st.write("- 👟 Safety Shoes")
    st.write("- 🥽 Goggles")

    st.divider()

    st.header("⚙️ Detection Settings")

    # PPE Selection
    st.subheader("Select PPE to Monitor:")
    selected_items = []

    for ppe_item in AVAILABLE_PPE_ITEMS.keys():
        if st.checkbox(ppe_item, value=True, key=f"check_{ppe_item}"):
            selected_items.append(ppe_item)

    # Update session state
    st.session_state.selected_ppe = selected_items

    # Create compliance classes based on selection
    COMPLIANCE_CLASSES = {item: AVAILABLE_PPE_ITEMS[item] for item in selected_items}

    if not selected_items:
        st.warning("⚠️ Please select at least one PPE item to monitor")
    else:
        st.success(f"✅ Monitoring {len(selected_items)} PPE item(s)")

    st.divider()

    st.header("📋 Detection Modes")
    st.write("**Image:** Upload single image")
    st.write("**Video:** Upload video file")
    st.write("**Webcam:** Use laptop camera")
    st.write("**Live Stream:** Connect to IP camera")

# Mode Selection
st.subheader("🎯 Select Detection Mode")
detection_mode = st.radio(
    "Choose input source:",
    ["📷 Upload Image", "🎥 Upload Video", "💻 Laptop Webcam", "📡 Live Stream Camera"],
    horizontal=True
)

st.divider()

# Load model once
model, error = load_model()
if error:
    st.error(error)
    st.stop()

# --- MODE 1: IMAGE UPLOAD ---
if detection_mode == "📷 Upload Image":
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "bmp"],
            key="image_upload"
        )

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)

    with col2:
        st.subheader("🔍 Analysis Results")

        if not st.session_state.selected_ppe:
            st.warning("⚠️ Please select at least one PPE item in the sidebar")
        elif uploaded_file:
            if st.button("✅ Check Compliance", key="check_image"):
                with st.spinner("🔄 Analyzing image..."):
                    results = process_image(model, image)
                    compliance_status, violations = analyze_ppe_compliance(results, COMPLIANCE_CLASSES)

                    if "VIOLATION" in compliance_status:
                        st.markdown(f"""<div class="compliance-box violation">⚠️ {compliance_status}</div>""",
                                    unsafe_allow_html=True)
                        st.subheader("🚨 Detected Violations:")
                        for idx, v in enumerate(violations, 1):
                            st.error(f"{idx}. {v}")

                        webhook_success, msg = trigger_webhook(violations)
                        if webhook_success:
                            st.success(f"✅ {msg}")
                        else:
                            st.warning(f"⚠️ {msg}")
                    else:
                        st.markdown(f"""<div class="compliance-box compliant">✅ {compliance_status}</div>""",
                                    unsafe_allow_html=True)

                    if results and results[0].boxes:
                        st.subheader("📸 Detection Results")
                        annotated = results[0].plot()
                        st.image(annotated, use_column_width=True)
        else:
            st.info("👆 Upload an image to begin")

# --- MODE 2: VIDEO UPLOAD ---
elif detection_mode == "🎥 Upload Video":
    st.subheader("📤 Upload Video")

    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video:
        st.video(uploaded_video)

    if not st.session_state.selected_ppe:
        st.warning("⚠️ Please select at least one PPE item in the sidebar")
    elif uploaded_video:
        if st.button("✅ Analyze Video", key="check_video", use_container_width=True):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_video.read())
                video_path = tmp_file.name

            progress_placeholder = st.progress(0)

            st.info("🔄 Processing video... This may take a while.")
            output_video_path, violation_frames = process_video(model, video_path, progress_placeholder)

            os.unlink(video_path)

            # Display results
            st.success("✅ Video processing complete!")

            # Show annotated output video
            st.subheader("🎬 Processed Video with Detections")
            if os.path.exists(output_video_path):
                with open(output_video_path, 'rb') as video_file:
                    video_bytes = video_file.read()
                    st.video(video_bytes)

                # Download button for processed video
                st.download_button(
                    label="⬇️ Download Processed Video",
                    data=video_bytes,
                    file_name="ppe_detection_output.mp4",
                    mime="video/mp4"
                )

            st.divider()

            # Show violation frames section
            if violation_frames:
                st.subheader("🚨 Violation Frames Summary")
                st.error(f"⚠️ Found {len(violation_frames)} frame(s) with violations")

                # Trigger webhook with all violations
                all_violations = []
                for vf in violation_frames:
                    all_violations.extend(vf['violations'])
                unique_violations = list(set(all_violations))

                webhook_success, msg = trigger_webhook(unique_violations)
                if webhook_success:
                    st.success(f"✅ {msg}")
                else:
                    st.warning(f"⚠️ {msg}")

                st.divider()

                # Display each violation frame
                for idx, vf in enumerate(violation_frames, 1):
                    with st.expander(f"🔍 Violation {idx} - Frame {vf['frame']} at {vf['time']:.2f}s",
                                     expanded=(idx <= 3)):
                        col1, col2 = st.columns([2, 1])

                        with col1:
                            st.image(vf['annotated_frame'], caption=f"Detection at {vf['time']:.2f}s",
                                     use_column_width=True)

                        with col2:
                            st.markdown("**Detected Violations:**")
                            for v in vf['violations']:
                                st.error(f"• {v}")
                            st.markdown(f"**Frame:** {vf['frame']}")
                            st.markdown(f"**Timestamp:** {vf['time']:.2f}s")

                # Clean up output video file
                if os.path.exists(output_video_path):
                    os.remove(output_video_path)
            else:
                st.success("✅ No violations detected in the entire video")
    else:
        st.info("👆 Upload a video file to begin analysis")

# --- MODE 3: WEBCAM ---
elif detection_mode == "💻 Laptop Webcam":
    st.subheader("💻 Live Webcam Detection")

    if not st.session_state.selected_ppe:
        st.warning("⚠️ Please select at least one PPE item in the sidebar")
    else:
        col1, col2 = st.columns([3, 1])

        with col2:
            start_btn = st.button("▶️ Start Camera", key="start_webcam", use_container_width=True)
            stop_btn = st.button("⏹️ Stop Camera", key="stop_webcam", use_container_width=True)

        frame_placeholder = st.empty()
        status_placeholder = st.empty()

        if stop_btn:
            st.session_state.stop_camera = True

        if start_btn:
            st.session_state.stop_camera = False
            process_webcam(model, frame_placeholder, status_placeholder)

# --- MODE 4: LIVE STREAM ---
elif detection_mode == "📡 Live Stream Camera":
    st.subheader("📡 Live Stream Detection")

    if not st.session_state.selected_ppe:
        st.warning("⚠️ Please select at least one PPE item in the sidebar")
    else:
        stream_url = st.text_input(
            "Enter Live Stream URL:",
            placeholder="rtsp://username:password@ip:port/stream or http://...",
            help="Examples: rtsp://192.168.1.100:554/stream1 or http://camera-ip/stream"
        )

        col1, col2 = st.columns([3, 1])

        with col2:
            start_stream = st.button("▶️ Start Stream", key="start_stream", disabled=not stream_url,
                                     use_container_width=True)
            stop_stream = st.button("⏹️ Stop Stream", key="stop_stream", use_container_width=True)

        frame_placeholder = st.empty()
        status_placeholder = st.empty()

        if stop_stream:
            st.session_state.stop_camera = True

        if start_stream and stream_url:
            st.session_state.stop_camera = False
            process_stream(model, stream_url, frame_placeholder, status_placeholder)

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #7f8c8d; font-size: 12px; margin-top: 20px;'>
        <p>PPE Compliance Detector | Powered by YOLOv8</p>
        <p>⚠️ This tool assists with safety compliance monitoring. Always follow your organization's safety protocols.</p>
    </div>
    """, unsafe_allow_html=True)