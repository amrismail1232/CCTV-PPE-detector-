import streamlit as st
import os
from PIL import Image
import requests
from ultralytics import YOLO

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
    </style>
    """, unsafe_allow_html=True)

# --- CONFIGURATION ---
MODEL_WEIGHTS_PATH = 'best.pt'

COMPLIANCE_CLASSES = {
    'Hardhat': 'NO-Hardhat',
    'Safety Vest': 'NO-Safety Vest',
    'Mask': 'NO-Mask',
}

DEFAULT_CONF_THRESHOLD = 0.2
WEBHOOK_URL = "https://hook.eu2.make.com/7zfi7nknm8e4v8836k2obp6jksrlmkqq"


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
            "timestamp": str(__import__('datetime').datetime.now())
        }
        response = requests.post(WEBHOOK_URL, json=payload, timeout=10)
        if response.status_code == 200:
            return True, "Automation triggered successfully"
        else:
            return False, f"Webhook failed with status {response.status_code}"
    except Exception as e:
        return False, f"Error triggering webhook: {str(e)}"


def run_detection(model_path, image):
    """Runs inference on the provided image."""
    if not os.path.exists(model_path):
        return None, f"ERROR: Model file '{model_path}' not found. Please ensure the model is in the directory."

    try:
        model = YOLO(model_path)
        results = model(image, conf=DEFAULT_CONF_THRESHOLD)
        return results, None
    except Exception as e:
        return None, f"Error during model inference: {str(e)}"


# --- MAIN APPLICATION ---

# Header
st.markdown("""
    <div class="main-header">
        <h1>🦺 PPE Safety Compliance Detector</h1>
        <p>Upload an image to check for Personal Protective Equipment (PPE) compliance</p>
    </div>
    """, unsafe_allow_html=True)

# Sidebar for information
with st.sidebar:
    st.header("ℹ️ Information")
    st.write("**Detects:**")
    st.write("- 🧢 Hard Hat")
    st.write("- 🦺 Safety Vest")
    st.write("- 😷 Mask")
    st.divider()
    st.write("**How to use:**")
    st.write("1. Upload an image")
    st.write("2. Click 'Check Compliance'")
    st.write("3. View results and detected violations")
    st.write("4. Violations trigger automatic alerts")

# Main content area
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image to analyze",
        type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

with col2:
    st.subheader("🔍 Analysis Results")

    if uploaded_file is not None:
        if st.button("✅ Check Compliance", key="check_btn", use_container_width=True):
            with st.spinner("🔄 Analyzing image..."):
                temp_image_path = "temp_image.jpg"
                image.save(temp_image_path)

                results, error = run_detection(MODEL_WEIGHTS_PATH, temp_image_path)

                if error:
                    st.error(f"❌ {error}")
                else:
                    compliance_status, violations = analyze_ppe_compliance(results, COMPLIANCE_CLASSES)

                    if "VIOLATION" in compliance_status:
                        st.markdown(
                            f"""<div class="compliance-box violation">⚠️ {compliance_status}</div>""",
                            unsafe_allow_html=True
                        )

                        st.subheader("🚨 Detected Violations:")
                        for idx, violation in enumerate(violations, 1):
                            st.error(f"{idx}. {violation}")

                        st.info("📡 Triggering automation alert...")
                        webhook_success, webhook_message = trigger_webhook(violations)

                        if webhook_success:
                            st.success(f"✅ {webhook_message}")
                        else:
                            st.warning(f"⚠️ {webhook_message}")

                    else:
                        st.markdown(
                            f"""<div class="compliance-box compliant">✅ {compliance_status}</div>""",
                            unsafe_allow_html=True
                        )
                        st.success("All personnel appear to be compliant with PPE requirements!")

                    if results and results[0].boxes:
                        st.subheader("📸 Annotated Detection Image")
                        annotated_image = results[0].plot()
                        st.image(annotated_image, caption="Detection Results", use_column_width=True)

                    if os.path.exists(temp_image_path):
                        os.remove(temp_image_path)
    else:
        st.info("👆 Please upload an image to get started")

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #7f8c8d; font-size: 12px; margin-top: 20px;'>
        <p>PPE Compliance Detector | Powered by YOLOv8</p>
        <p>⚠️ This tool is designed to assist with safety compliance monitoring. Always follow your organization's safety protocols.</p>
    </div>
    """, unsafe_allow_html=True)