import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering
import torch
from ultralytics import YOLO
import os
from torchvision import transforms, models
import torch.nn as nn


# Show title and description.
st.title("Diabetic Retinopathy")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# --- Load Models ---
@st.cache_resource
def load_models():
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    blip_model = BlipForQuestionAnswering.from_pretrained("BlipModel/").to(device)
    yolo = YOLO("best.pt")
    classification_model = models.resnet18(pretrained=False)
    classification_model.fc = nn.Linear(classification_model.fc.in_features, 7)  # 7 classes
    classification_model.load_state_dict(torch.load("dr_severity_resnet.pth", map_location=torch.device("cpu")))
    classification_model.to(device)
    return blip_processor, blip_model, yolo, classification_model

processor, blip_model, yolo_model, classification_model = load_models()

# --- Inference Functions ---
def run_yolo(image_path):
    results = yolo_model.predict(image_path, save=True, imgsz=640, conf=0.3, project="runs/detect",  name="inference", exist_ok=True )
    output_dir = "runs/detect/inference"
    detected_img_path = os.path.join(output_dir, os.path.basename(image_path).replace(".png", ".jpg"))
    return detected_img_path

def classify_dr(image_path):
    classification_model.eval()
    transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])])
    class_names = ["1. No DR signs","2. Mild (or early) NPDR","3. Moderate NPDR","4. Severe NPDR","5. Very Severe NPDR","6. PDR","7. Advanced PDR"]
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)
    output = classification_model(input_tensor)
    _, pred = torch.max(output, 1)
    class_label = class_names[pred.item()]
    return class_label

def ask_blip(image_path, question):
    image = Image.open(image_path).convert("RGB")
    encoding = processor(image, question, return_tensors="pt").to(device)
    outputs = blip_model.generate(**encoding,max_new_tokens=1000000)
    return processor.decode(outputs[0], skip_special_tokens=True)

# --- Streamlit UI ---
st.title("VQA Assistant")

uploaded_file = st.file_uploader("Upload a retina image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    image_path = os.path.join("uploads", uploaded_file.name)
    os.makedirs("uploads", exist_ok=True)
    with open(image_path, "wb") as f:
        f.write(uploaded_file.read())

    st.image(image_path, caption="Original Image")

    if "cached_img_path" not in st.session_state or st.session_state.cached_img_path != image_path:
        st.session_state.detected_img = run_yolo(image_path)
        st.session_state.classification = classify_dr(image_path)
        st.session_state.cached_img_path = image_path
        st.success("✅ YOLO Segmentation and Classification processed!")
    
    st.image(st.session_state.detected_img, caption="📍 YOLO Output", use_container_width=True)
    st.markdown(f"** DR Severity (Classification):** `{st.session_state.classification}`")

    with st.form("ask_vqa"):
        user_question = st.text_input("Ask a question about the image:")
        submit = st.form_submit_button("Ask")

        if submit and user_question:
            answer = ask_blip(image_path, user_question)
            st.markdown(f"** VQA Answer: ** {answer}")
    
    st.markdown("-- Need More Info? Ask again. --")
    st.markdown("⬆ OR Upload a new image above to start over.")
