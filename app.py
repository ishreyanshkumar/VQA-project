import streamlit as st
from PIL import Image
import os
import torch
import json
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import asyncio

# Import project-specific modules
# We are assuming 'src' is in the same directory or on the python path
from src.feature_extractor import load_feature_model, extract_features, get_visualization_image
from src.model_definitions import SOTA_VQA_E_Model, Config
from src.inference import load_vqa_model, run_vqa_inference
from src.llm_summarizer import generate_llm_summary

# --- Page Configuration ---
st.set_page_config(
    page_title="VQA with LLM Explanations",
    layout="wide"
)

# --- File Paths (Relative to repository root) ---
# Ensure these paths are correct in your deployed environment
VOCAB_PATH = "static/vocab_mappings.json"
VQA_MODEL_PATH = "models/vqa_model.pth" # Placeholder - User must add this
DETECTRON_CONFIG_PATH = "configs/detectron_config.yaml" # Placeholder - User must add this
DETECTRON_WEIGHTS_PATH = "models/detectron_model.pkl" # Placeholder - User must add this

# --- Model Loading (Cached) ---

@st.cache_resource
def load_all_models():
    """Loads all models and mappings into memory."""
    
    # Check for essential files
    if not os.path.exists(VQA_MODEL_PATH):
        st.error(f"VQA model not found at {VQA_MODEL_PATH}. Please download it per the README instructions.")
        return None
    if not os.path.exists(DETECTRON_CONFIG_PATH):
        st.error(f"Detectron config not found at {DETECTRON_CONFIG_PATH}. Please add it per the README.")
        return None
    if not os.path.exists(DETECTRON_WEIGHTS_PATH):
        st.error(f"Detectron weights not found at {DETECTRON_WEIGHTS_PATH}. Please download them per the README.")
        return None
    if not os.path.exists(VOCAB_PATH):
        st.error(f"Vocab file not found at {VOCAB_PATH}.")
        return None

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        with open(VOCAB_PATH, 'r') as f:
            mappings = json.load(f)
            
        # 1. Load VQA Model
        vqa_model, vqa_config = load_vqa_model(VQA_MODEL_PATH, mappings, device)
        
        # 2. Load Feature Extractor Model
        feature_model, feature_cfg = load_feature_model(DETECTRON_CONFIG_PATH, DETECTRON_WEIGHTS_PATH, device.type)
        
        return vqa_model, vqa_config, feature_model, feature_cfg, mappings, device
    except Exception as e:
        st.error(f"Error loading models: {e}. Please check your model and config files.")
        return None

# --- Main UI ---
async def main():
    st.title("🖼️🧠 Visual Question Answering with LLM Explanations")
    st.markdown("Upload an image and ask a question. The VQA model will provide an answer and a step-by-step explanation. A Gemini model will then generate a final, comprehensive summary.")

    # Load models
    models_loaded = load_all_models()

    if models_loaded:
        vqa_model, vqa_config, feature_model, feature_cfg, mappings, device = models_loaded

        # --- UI Layout ---
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("1. Upload Your Image")
            uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
            
            st.subheader("2. Ask a Question")
            question_text = st.text_input("e.g., 'What is the person doing?'")

            submit_button = st.button("Get Answer and Explanation", type="primary")

        with col2:
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Your Uploaded Image", use_column_width=True)
            else:
                st.info("Please upload an image to begin.")

        # --- Processing ---
        if submit_button and uploaded_file is not None and question_text:
            with st.spinner("Processing... This may take a moment."):
                temp_image_path = ""
                try:
                    # 1. Save temp file to get a path
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        temp_image_path = tmp_file.name

                    # 2. Extract Features
                    st.info("Step 1: Extracting visual features from image...")
                    features_np, bboxes_np = extract_features(
                        feature_model, feature_cfg, temp_image_path, max_features=100
                    )
                    
                    # 3. Run VQA Inference
                    st.info("Step 2: Running VQA model for answer and explanation...")
                    vqa_answer, explanation, top5_predictions = run_vqa_inference(
                        vqa_model, vqa_config, mappings, features_np, question_text, device
                    )

                    # 4. Generate LLM Summary (Async call)
                    st.info("Step 3: Generating LLM summary...")
                    llm_summary = await generate_llm_summary(
                        question_text, vqa_answer, top5_predictions, explanation
                    )

                    st.success("Analysis Complete!")

                    # --- Display Results ---
                    st.divider()
                    st.subheader(f"Question: {question_text}")
                    
                    tab1, tab2, tab3, tab4 = st.tabs(["Summary", "Model Answer", "Visuals", "Top 5 Predictions"])

                    with tab1:
                        st.subheader("🧠 Comprehensive Summary (from Gemini)")
                        st.write(llm_summary)

                    with tab2:
                        st.subheader("🤖 VQA Model Answer")
                        st.markdown(f"## {vqa_answer}")
                        st.subheader("🤖 VQA Model's Rationale (Explanation)")
                        st.write(explanation)

                    with tab4:
                        st.subheader("📊 Top 5 Predictions")
                        st.dataframe(top5_predictions, use_container_width=True)

                    with tab3:
                        st.subheader("Visualized Features")
                        st.markdown(f"The model identified **{len(bboxes_np)}** key features to analyze.")
                        viz_image = get_visualization_image(temp_image_path, bboxes_np)
                        st.pyplot(viz_image)

                except Exception as e:
                    st.error(f"An error occurred: {e}")
                finally:
                    # Clean up temp file
                    if temp_image_path and os.path.exists(temp_image_path):
                        os.remove(temp_image_path)

    elif not models_loaded:
        st.warning("Models could not be loaded. Please check the file paths in the `models/`, `configs/`, and `static/` directories and follow the README instructions.")

if __name__ == "__main__":
    asyncio.run(main())