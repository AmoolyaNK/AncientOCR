import streamlit as st
import torch
import json
from PIL import Image
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from ocr_model import KannadaOCRModel
from PIL import ImageEnhance

# ------------------------------------------------
# CONFIG
# ------------------------------------------------
MODEL_PATH = "best_kannada_ocr_model.pth"
MAPPING_PATH = "char_mappings.json"
DEVICE = torch.device("cpu")

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------
st.set_page_config(
    page_title="🗿 Ancient Kannada Inscription OCR",
    page_icon="🗿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------
# ENHANCED STYLING
# ------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Kannada:wght@400;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0f0a06 0%, #1a110c 50%, #2d1b13 100%);
        color: #f4e4c1;
        font-family: 'Noto Sans Kannada', sans-serif;
    }
    
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(45deg, #8b4513, #a0522d);
        border-radius: 20px;
        margin: 1rem 0 2rem 0;
        box-shadow: 0 8px 32px rgba(139, 69, 19, 0.3);
    }
    
    .hero-title {
        font-size: 3.5rem;
        color: #ffd700;
        margin: 0;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    
    .hero-subtitle {
        font-size: 1.4rem;
        color: #f4e4c1;
        margin: 1rem 0 0 0;
        font-weight: 400;
    }
    
    .info-box {
        background: rgba(26, 17, 12, 0.8);
        border: 2px solid #8b4513;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1.5rem 0;
        text-align: center;
        font-size: 1rem;
        line-height: 1.5;
    }
    
    .section-header {
        text-align: center;
        font-size: 2.2rem;
        color: #ffd700;
        margin: 2rem 0 1rem 0;
        font-weight: 600;
    }
    
    .upload-container {
        background: linear-gradient(135deg, #1a110c, #2d1b13);
        border: 3px dashed #8b4513;
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin: 2rem 0;
    }
    
    .upload-text {
        font-size: 1.2rem;
        color: #f4e4c1;
        margin-bottom: 1rem;
    }
    
    .result-container {
        background: linear-gradient(135deg, #2d1b13, #3d2b1d);
        border: 3px solid #ffd700;
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 10px 30px rgba(255, 215, 0, 0.2);
    }
    
    .recognized-char {
        font-size: 5rem;
        color: #ffd700;
        margin: 1rem 0;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    
    .confidence-score {
        font-size: 1.5rem;
        color: #90ee90;
        font-weight: 600;
    }
    
    .ranking-item {
        background: linear-gradient(135deg, #1a110c, #2d1b13);
        border: 2px solid #8b4513;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        transition: transform 0.3s ease;
    }
    
    .ranking-item:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(139, 69, 19, 0.4);
    }
    
    .rank-number {
        background: #ffd700;
        color: #1a110c;
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    
    .rank-char {
        font-size: 3rem;
        color: #ffd700;
        font-weight: 600;
        margin: 0 2rem;
    }
    
    .rank-confidence {
        font-size: 1.3rem;
        color: #90ee90;
        font-weight: 600;
    }
    
    .sidebar-content {
        background: linear-gradient(135deg, #1a110c, #2d1b13);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    .sidebar-title {
        color: #ffd700;
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .sidebar-text {
        color: #f4e4c1;
        font-size: 0.95rem;
        line-height: 1.5;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# TRANSLATIONS
# ------------------------------------------------
TRANSLATIONS = {
    "english": {
        "title": "🗿 Ancient Kannada Inscription OCR",
        "subtitle": "Advanced AI-powered recognition of ancient Kannada stone inscriptions",
        "description": "Unlock the secrets of Karnataka's rich heritage with cutting-edge OCR technology. Our deep learning model specializes in recognizing ancient Kannada characters from historical stone inscriptions with exceptional accuracy.",
        "upload_title": "📤 Upload Inscription Image",
        "upload_desc": "Upload a clear, cropped image containing a single Kannada character from an ancient inscription",
        "upload_button": "Choose Image File (JPG, JPEG, PNG)",
        "prediction_title": "🔍 Recognition Results",
        "recognized_char": "Recognized Character",
        "confidence": "Confidence Score",
        "tab1": "📊 Confidence Analysis",
        "tab2": "🏆 Top 5 Predictions",
        "chart_title": "Character Recognition Confidence Distribution",
        "about_title": "ℹ️ About This System",
        "about_desc": "This OCR system uses advanced deep learning techniques to recognize ancient Kannada characters. Built with PyTorch and trained on historical manuscript data.",
        "tech_title": "🛠️ Technology Stack",
        "tech1": "• PyTorch - Deep Learning Framework",
        "tech2": "• Streamlit - Web Interface",
        "tech3": "• PIL - Image Processing",
        "tech4": "• Matplotlib - Visualization",
        "instructions_title": "📋 How to Use",
        "inst1": "1. Upload a clear image of a single character",
        "inst2": "2. Wait for AI processing",
        "inst3": "3. View results and confidence scores",
        "inst4": "4. Explore detailed analytics",
        "no_upload": "📸 Please upload an image to begin character recognition"
    },
    "kannada": {
        "title": "🗿 ಪ್ರಾಚೀನ ಕನ್ನಡ ಶಿಲಾಶಾಸನ OCR",
        "subtitle": "ಪ್ರಾಚೀನ ಕನ್ನಡ ಶಿಲಾಶಾಸನಗಳ ಸುಧಾರಿತ AI ಆಧಾರಿತ ಗುರುತಿಸುವಿಕೆ",
        "description": "ಅತ್ಯಾಧುನಿಕ OCR ತಂತ್ರಜ್ಞಾನದೊಂದಿಗೆ ಕರ್ನಾಟಕದ ಶ್ರೀಮಂತ ಪರಂಪರೆಯ ರಹಸ್ಯಗಳನ್ನು ಅನ್ಲಾಕ್ ಮಾಡಿ. ನಮ್ಮ ಡೀಪ್ ಲರ್ನಿಂಗ್ ಮಾದರಿಯು ಐತಿಹಾಸಿಕ ಶಿಲಾಶಾಸನಗಳಿಂದ ಪ್ರಾಚೀನ ಕನ್ನಡ ಅಕ್ಷರಗಳನ್ನು ಅಸಾಧಾರಣ ನಿಖರತೆಯೊಂದಿಗೆ ಗುರುತಿಸುವಲ್ಲಿ ಪರಿಣತಿ ಹೊಂದಿದೆ.",
        "upload_title": "📤 ಶಿಲಾಶಾಸನ ಚಿತ್ರ ಅಪ್ಲೋಡ್ ಮಾಡಿ",
        "upload_desc": "ಪ್ರಾಚೀನ ಶಿಲಾಶಾಸನದಿಂದ ಒಂದೇ ಕನ್ನಡ ಅಕ್ಷರವನ್ನು ಹೊಂದಿರುವ ಸ್ಪಷ್ಟ, ಕ್ರಾಪ್ ಮಾಡಿದ ಚಿತ್ರವನ್ನು ಅಪ್ಲೋಡ್ ಮಾಡಿ",
        "upload_button": "ಚಿತ್ರ ಫೈಲ್ ಆಯ್ಕೆಮಾಡಿ (JPG, JPEG, PNG)",
        "prediction_title": "🔍 ಗುರುತಿಸುವಿಕೆ ಫಲಿತಾಂಶಗಳು",
        "recognized_char": "ಗುರುತಿಸಿದ ಅಕ್ಷರ",
        "confidence": "ವಿಶ್ವಾಸಾರ್ಹತೆ ಸ್ಕೋರ್",
        "tab1": "📊 ವಿಶ್ವಾಸಾರ್ಹತೆ ವಿಶ್ಲೇಷಣೆ",
        "tab2": "🏆 ಟಾಪ್ 5 ಭವಿಷ್ಯವಾಣಿಗಳು",
        "chart_title": "ಅಕ್ಷರ ಗುರುತಿಸುವಿಕೆ ವಿಶ್ವಾಸಾರ್ಹತೆ ವಿತರಣೆ",
        "about_title": "ℹ️ ಈ ವ್ಯವಸ್ಥೆಯ ಬಗ್ಗೆ",
        "about_desc": "ಈ OCR ವ್ಯವಸ್ಥೆಯು ಪ್ರಾಚೀನ ಕನ್ನಡ ಅಕ್ಷರಗಳನ್ನು ಗುರುತಿಸಲು ಸುಧಾರಿತ ಡೀಪ್ ಲರ್ನಿಂಗ್ ತಂತ್ರಗಳನ್ನು ಬಳಸುತ್ತದೆ. PyTorch ನೊಂದಿಗೆ ನಿರ್ಮಿಸಲಾಗಿದೆ ಮತ್ತು ಐತಿಹಾಸಿಕ ಹಸ್ತಪ್ರತಿ ಡೇಟಾದಲ್ಲಿ ತರಬೇತಿ ಪಡೆದಿದೆ.",
        "tech_title": "🛠️ ತಂತ್ರಜ್ಞಾನ ಸ್ಟಾಕ್",
        "tech1": "• PyTorch - ಡೀಪ್ ಲರ್ನಿಂಗ್ ಫ್ರೇಮ್ವರ್ಕ್",
        "tech2": "• Streamlit - ವೆಬ್ ಇಂಟರ್ಫೇಸ್",
        "tech3": "• PIL - ಚಿತ್ರ ಪ್ರಕ್ರಿಯೆ",
        "tech4": "• Matplotlib - ದೃಶ್ಯೀಕರಣ",
        "instructions_title": "📋 ಬಳಸುವ ವಿಧಾನ",
        "inst1": "1. ಒಂದೇ ಅಕ್ಷರದ ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಅಪ್ಲೋಡ್ ಮಾಡಿ",
        "inst2": "2. AI ಪ್ರಕ್ರಿಯೆಗಾಗಿ ಕಾಯಿರಿ",
        "inst3": "3. ಫಲಿತಾಂಶಗಳು ಮತ್ತು ವಿಶ್ವಾಸಾರ್ಹತೆ ಸ್ಕೋರ್ಗಳನ್ನು ವೀಕ್ಷಿಸಿ",
        "inst4": "4. ವಿವರವಾದ ವಿಶ್ಲೇಷಣೆಯನ್ನು ಅನ್ವೇಷಿಸಿ",
        "no_upload": "📸 ಅಕ್ಷರ ಗುರುತಿಸುವಿಕೆಯನ್ನು ಪ್ರಾರಂಭಿಸಲು ದಯವಿಟ್ಟು ಚಿತ್ರವನ್ನು ಅಪ್ಲೋಡ್ ಮಾಡಿ"
    }
}

# ------------------------------------------------
# LANGUAGE SELECTION
# ------------------------------------------------
lang_options = ["English", "ಕನ್ನಡ (Kannada)"]
selected_lang = st.sidebar.radio("🌐 Language / ಭಾಷೆ", lang_options)
lang_key = "english" if selected_lang == "English" else "kannada"
t = TRANSLATIONS[lang_key]

# ------------------------------------------------
# MAIN HEADER
# ------------------------------------------------
st.markdown(f"""
<div class="main-header">
    <div class="hero-title">{t['title']}</div>
    <div class="hero-subtitle">{t['subtitle']}</div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------
# DESCRIPTION
# ------------------------------------------------
st.markdown(f"""
<div class="info-box">
    {t['description']}
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------
# LOAD MAPPINGS
# ------------------------------------------------
with open(MAPPING_PATH, "r", encoding="utf-8") as f:
    mappings = json.load(f)

idx_to_char = {int(k): v for k, v in mappings["idx_to_char"].items()}
NUM_CLASSES = len(idx_to_char)

# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------
@st.cache_resource
def load_model():
    model = KannadaOCRModel(num_classes=NUM_CLASSES)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model

model = load_model()

# ------------------------------------------------
# PREPROCESS
# ------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess(img):
    img = ImageEnhance.Contrast(img).enhance(1.2)
    img = ImageEnhance.Sharpness(img).enhance(1.1)
    return img

# ------------------------------------------------
# UPLOAD SECTION
# ------------------------------------------------
st.markdown(f"<div class='section-header'>{t['upload_title']}</div>", unsafe_allow_html=True)

st.markdown(f"""
<div class="upload-container">
    <div class="upload-text">{t['upload_desc']}</div>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader(
    t['upload_button'],
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    # Display uploaded image
    img = Image.open(uploaded).convert("RGB")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(img, caption="Uploaded Image", width=350)
    
    # Preprocess and predict
    img_processed = preprocess(img)
    tensor = transform(img_processed).unsqueeze(0)
    
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()
    
    prediction = idx_to_char[predicted_idx]
    confidence = probabilities[predicted_idx].item() * 100
    
    # ------------------------------------------------
    # RESULTS SECTION
    # ------------------------------------------------
    st.markdown(f"<div class='section-header'>{t['prediction_title']}</div>", unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="result-container">
        <h3 style="color:#ffd700; margin-bottom: 1rem;">{t['recognized_char']}</h3>
        <div class="recognized-char">{prediction}</div>
        <div class="confidence-score">{t['confidence']}: {confidence:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

    # ------------------------------------------------
    # ANALYTICS TABS
    # ------------------------------------------------
    tab1, tab2 = st.tabs([t['tab1'], t['tab2']])
    
    with tab1:
        # Get top 5 predictions
        top_probs, top_indices = torch.topk(probabilities, 5)
        top_chars = [idx_to_char[idx.item()] for idx in top_indices]
        scores = [prob.item() * 100 for prob in top_probs]
        
        # Create professional chart
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('#0f0a06')
        ax.set_facecolor('#0f0a06')
        
        # Create vertical bar chart with gradient colors
        colors = ['#ffd700', '#daa520', '#b8860b', '#cd853f', '#8fbc8f']
        bars = ax.bar(range(len(scores)), scores, color=colors, width=0.7, alpha=0.9)
        
        # Add character names on X-axis
        ax.set_xticks(range(len(top_chars)))
        ax.set_xticklabels(top_chars, fontsize=20, color='#f4e4c1', fontweight='bold')
        
        # Add percentage labels on top of bars
        for i, (bar, score) in enumerate(zip(bars, scores)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{score:.1f}%', ha='center', va='bottom',
                   color='white', fontsize=14, fontweight='bold')
        
        # Styling
        ax.set_ylim(0, max(scores) + 10)
        ax.set_ylabel('Confidence (%)', fontsize=16, color='#f4e4c1', fontweight='bold')
        ax.set_xlabel('Characters', fontsize=16, color='#f4e4c1', fontweight='bold')
        ax.set_title(t['chart_title'], fontsize=20, color='#ffd700', fontweight='bold', pad=20)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#8b4513')
        ax.spines['left'].set_color('#8b4513')
        ax.tick_params(colors='#f4e4c1', labelsize=12)
        
        # Add grid for better readability
        ax.grid(True, alpha=0.3, color='#8b4513', linestyle='--')
        ax.set_axisbelow(True)
        
        st.pyplot(fig)
        plt.close(fig)
    
    with tab2:
        st.markdown(f"<h4 style='color:#ffd700; text-align:center; margin-bottom:2rem;'>{t['tab2']}</h4>", unsafe_allow_html=True)
        
        # Professional ranking display
        for i, (char, score) in enumerate(zip(top_chars, scores), 1):
            # Color coding based on rank
            if i == 1:
                border_color = "#ffd700"  # Gold for 1st
            elif i == 2:
                border_color = "#c0c0c0"  # Silver for 2nd
            elif i == 3:
                border_color = "#cd7f32"  # Bronze for 3rd
            else:
                border_color = "#8b4513"  # Default brown
            
            st.markdown(f"""
            <div class="ranking-item" style="border-color: {border_color};">
                <div class="rank-number">{i}</div>
                <div class="rank-char">{char}</div>
                <div class="rank-confidence">{score:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

else:
    st.markdown(f"<p style='text-align:center; color:#f4e4c1; font-size:1.3rem; margin:3rem 0;'>{t['no_upload']}</p>", unsafe_allow_html=True)

# ------------------------------------------------
# SIDEBAR CONTENT
# ------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-content">
        <div class="sidebar-title">{t['about_title']}</div>
        <div class="sidebar-text">{t['about_desc']}</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="sidebar-content">
        <div class="sidebar-title">{t['tech_title']}</div>
        <div class="sidebar-text">{t['tech1']}</div>
        <div class="sidebar-text">{t['tech2']}</div>
        <div class="sidebar-text">{t['tech3']}</div>
        <div class="sidebar-text">{t['tech4']}</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="sidebar-content">
        <div class="sidebar-title">{t['instructions_title']}</div>
        <div class="sidebar-text">{t['inst1']}</div>
        <div class="sidebar-text">{t['inst2']}</div>
        <div class="sidebar-text">{t['inst3']}</div>
        <div class="sidebar-text">{t['inst4']}</div>
    </div>
    """, unsafe_allow_html=True)