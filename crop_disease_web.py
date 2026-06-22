import os
import json
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Smart Crop Disease Detector",
    page_icon="🍃",
    layout="wide"
)

# --- SIDEBAR CONFIGURATION (Supported Crops) ---
with st.sidebar:
    st.markdown("### 🌾 Supported Crops")
    st.markdown("""
    Our AI system identifies disease conditions across **13 different plants** and **34 categories**:
    
    - **Apple** (Scab, Black Rot, Rust, Healthy)
    - **Blueberry** (Healthy)
    - **Cherry** (Mildew, Healthy)
    - **Grape** (Black Rot, Esca, Blight, Healthy)
    - **Orange** (Citrus Greening)
    - **Peach** (Bacterial Spot, Healthy)
    - **Pepper, Bell** (Bacterial Spot, Healthy)
    - **Potato** (Early/Late Blight, Healthy)
    - **Raspberry** (Healthy)
    - **Soybean** (Healthy)
    - **Squash** (Powdery Mildew)
    - **Strawberry** (Leaf Scorch, Healthy)
    - **Tomato** (Spot, Blights, Mold, Mites, Viruses, Healthy)
    """)
    st.markdown("---")
    st.markdown("💡 *Ensure photos are clear and well-lit for optimal diagnostic accuracy.*")

# --- THEME STYLING INJECTION (Premium Light Theme) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    /* Hide default Streamlit options to remove Print / Screen Recording */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stHeader"] {display: none !important;}
    
    html, body, [data-testid="stAppViewContainer"], .main {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: #f8fafc !important;
        color: #0f172a !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #f8fafc;
    }
    ::-webkit-scrollbar-thumb {
        background: #cbd5e1;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #94a3b8;
    }
    
    /* File Uploader styling */
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px dashed rgba(16, 185, 129, 0.4) !important;
        border-radius: 12px;
        padding: 15px;
        transition: all 0.3s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #10b981 !important;
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.1);
    }
    
    /* Hero Banner */
    .hero-container {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(5, 150, 105, 0.04) 100%);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 16px;
        padding: 35px 20px;
        text-align: center;
        position: relative;
        overflow: hidden;
        margin-bottom: 30px;
        box-shadow: 0 10px 25px rgba(16, 185, 129, 0.08);
    }
    .hero-glow {
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(16, 185, 129, 0.06) 0%, transparent 60%);
        pointer-events: none;
    }
    .hero-title {
        font-size: 2.3rem !important;
        font-weight: 800 !important;
        background: linear-gradient(90deg, #059669, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 !important;
        padding-bottom: 5px !important;
        text-shadow: 0 2px 10px rgba(16, 185, 129, 0.05);
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem !important;
        color: #475569 !important;
        margin: 8px 0 0 0 !important;
        font-weight: 500 !important;
        letter-spacing: 0.5px;
    }
    
    /* Custom container style to look like cards */
    div[data-testid="stContainerBorder"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.03) !important;
        padding: 24px !important;
        margin-bottom: 20px !important;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="stContainerBorder"]:hover {
        border-color: rgba(16, 185, 129, 0.3) !important;
    }
    
    /* Section Title */
    .section-title {
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
        margin-bottom: 20px !important;
        display: flex;
        align-items: center;
        gap: 8px;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 10px;
    }
    
    /* Status Badge */
    .status-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-top: 5px;
        margin-bottom: 15px;
    }
    .status-healthy {
        background: rgba(16, 185, 129, 0.1);
        color: #059669;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .status-diseased {
        background: rgba(239, 68, 68, 0.08);
        color: #dc2626;
        border: 1px solid rgba(239, 68, 68, 0.2);
    }
    
    /* Styling Streamlit native Alert/Info/Success/Warning containers */
    div[data-testid="stAlert"] {
        border-radius: 12px !important;
        padding: 16px !important;
        border: 1px solid #cbd5e1 !important;
        color: #0f172a !important;
    }
    /* Info Alert (Symptoms - Sky blue highlight) */
    div[data-testid="stAlert"]:has(svg[aria-label="Info"]) {
        background-color: #f0f9ff !important;
        border-left: 5px solid #0284c7 !important;
        border-color: #bae6fd !important;
    }
    /* Warning Alert (Medicine - Amber/Orange highlight) */
    div[data-testid="stAlert"]:has(svg[aria-label="Warning"]) {
        background-color: #fffbeb !important;
        border-left: 5px solid #d97706 !important;
        border-color: #fde68a !important;
    }
    /* Success Alert (Care - Emerald green highlight) */
    div[data-testid="stAlert"]:has(svg[aria-label="Success"]) {
        background-color: #f0fdf4 !important;
        border-left: 5px solid #059669 !important;
        border-color: #bbf7d0 !important;
    }
    
    /* Set alert text to dark slate for high contrast */
    div[data-testid="stAlert"] p, div[data-testid="stAlert"] div {
        color: #1e293b !important;
        font-size: 0.95rem !important;
        line-height: 1.6 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Disease database containing detailed symptoms, medicine, and care instructions
DISEASE_DB = {
    "Apple___Apple_scab": {
        "plant": "Apple",
        "condition": "Apple Scab (Fungal Infection)",
        "symptoms": "Olive-green to black velvety spots on leaves; distorted leaves that fall off early; scabby lesions on fruits.",
        "medicine": "Apply Chlorothalonil, Captan, or Mancozeb fungicides. Organic option: Copper or sulfur sprays.",
        "care": "Rake and destroy fallen leaves in autumn to prevent overwintering; prune branches to improve air circulation; choose resistant varieties."
    },
    "Apple___Black_rot": {
        "plant": "Apple",
        "condition": "Black Rot (Fungal Infection)",
        "symptoms": "Reddish-brown spots on leaves forming 'frog-eyes'; infected fruit turns black, rots, and mummifies; bark cankers.",
        "medicine": "Apply Captan or copper-based fungicides. Prune out infected areas during winter.",
        "care": "Prune out dead wood, cankers, and remove all mummified fruit from the tree and ground. Sanitize pruning tools."
    },
    "Apple___Cedar_apple_rust": {
        "plant": "Apple",
        "condition": "Cedar Apple Rust (Fungal Infection)",
        "symptoms": "Bright yellow-orange spots on the upper leaf surface; orange-brown tube-like structures on the underside.",
        "medicine": "Apply Myclobutanil or Immunox fungicides during early spring.",
        "care": "Remove nearby host red cedar/juniper trees if possible; prune out galls from junipers during their dormant season."
    },
    "Apple___healthy": {
        "plant": "Apple",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Leaves are green, firm, and show no signs of spotting, discoloration, or leaf decay.",
        "medicine": "No fungicides or chemical treatment needed.",
        "care": "Maintain regular watering at the base; apply organic fertilizer in spring; prune annually to keep the canopy open."
    },
    "Blueberry___healthy": {
        "plant": "Blueberry",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Green leaves, strong woody branches, no spotting or leaf drop.",
        "medicine": "No treatment required.",
        "care": "Ensure the soil remains highly acidic (pH 4.5-5.2); mulch with pine needles or peat moss; water weekly."
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "plant": "Cherry",
        "condition": "Powdery Mildew (Fungal Infection)",
        "symptoms": "White, powdery fungal patches on the undersides of leaves; leaves curl upward and drop prematurely.",
        "medicine": "Apply sulfur fungicides, potassium bicarbonate, or neem oil sprays.",
        "care": "Prune lower branches to increase airflow and sunlight; avoid overhead watering; clean up fallen leaves."
    },
    "Cherry_(including_sour)___healthy": {
        "plant": "Cherry",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Leaves are bright green, flat, and free of powdery coatings or lesions.",
        "medicine": "No treatment required.",
        "care": "Prune during late winter to keep the tree open; water deeply but infrequently; apply mulch to retain soil moisture."
    },
    "Grape___Black_rot": {
        "plant": "Grape",
        "condition": "Black Rot (Fungal Infection)",
        "symptoms": "Small brown spots on leaves; fruit turns brown, shrivels, and becomes a hard, black, mummified berry.",
        "medicine": "Apply Mancozeb, Captan, or Myclobutanil fungicides from early bloom until harvest.",
        "care": "Remove and destroy all mummified fruit; prune vines to keep them off the ground and maximize air circulation."
    },
    "Grape___Esca_(Black_Measles)": {
        "plant": "Grape",
        "condition": "Esca / Black Measles (Fungal Complex)",
        "symptoms": "Interveinal chlorosis (tiger-stripe leaves); dark spots or streaks on grape skins; vine dieback.",
        "medicine": "Protect pruning wounds with fungicidal paste. Apply systemic fungicides in early season.",
        "care": "Prune during dry weather to prevent spore entry; remove and burn severely infected vines; manage vine vigor."
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "plant": "Grape",
        "condition": "Leaf Blight (Fungal Infection)",
        "symptoms": "Dull brown leaf spots that enlarge and dry out; severe infection leads to leaf drop and stunted grape clusters.",
        "medicine": "Apply copper-based fungicides or Mancozeb sprays.",
        "care": "Rake and burn fallen leaves; apply mulch around the base; water vines at ground level to keep leaves dry."
    },
    "Grape___healthy": {
        "plant": "Grape",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Vines are strong, leaves are green and broad, clusters are firm and clean.",
        "medicine": "No treatment required.",
        "care": "Train vines on a strong trellis; prune heavily during winter to stimulate new, healthy fruiting wood."
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "plant": "Orange / Citrus",
        "condition": "Huanglongbing / Citrus Greening (Bacterial Infection)",
        "symptoms": "Mottled yellow leaves; small, bitter, lopsided green fruit; dieback of branches; tree decline.",
        "medicine": "There is no chemical cure for the bacteria. Control the vector insect (Asian Citrus Psyllid) using systemic insecticides.",
        "care": "Remove and destroy infected trees immediately to prevent spread; buy certified disease-free nursery stock."
    },
    "Peach___Bacterial_spot": {
        "plant": "Peach",
        "condition": "Bacterial Spot (Bacterial Infection)",
        "symptoms": "Water-soaked spots on leaves that turn brown and drop out (shot-hole appearance); cracked skin on peaches.",
        "medicine": "Apply copper sprays or Oxytetracycline during late fall and early spring before bloom.",
        "care": "Avoid high-nitrogen fertilizers which cause overly lush foliage; select resistant varieties; prune for airflow."
    },
    "Peach___healthy": {
        "plant": "Peach",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Leaves are smooth, bright green, and long; branches are sturdy and disease-free.",
        "medicine": "No treatment required.",
        "care": "Thin out peaches in early summer to prevent branch breakage; prune annually; water deeply during dry spells."
    },
    "Pepper,_bell___Bacterial_spot": {
        "plant": "Pepper (Bell)",
        "condition": "Bacterial Spot (Bacterial Infection)",
        "symptoms": "Small, raised, dark spots on leaves and fruit; leaves turn yellow and drop off, exposing fruit to sunscald.",
        "medicine": "Apply copper-based bactericides combined with Mancozeb.",
        "care": "Use certified clean seed; practice a 3-year crop rotation; avoid working in the garden when leaves are wet."
    },
    "Pepper,_bell___healthy": {
        "plant": "Pepper (Bell)",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Leaves are dark green, upright, and free of spots or curling.",
        "medicine": "No treatment required.",
        "care": "Keep soil moist but not soggy; stake plants if they carry heavy fruit loads; mulch with straw to prevent weed growth."
    },
    "Potato___Early_blight": {
        "plant": "Potato",
        "condition": "Early Blight (Fungal Infection)",
        "symptoms": "Dark, concentric target-like spots on older leaves; leaves eventually die and drop; dark sunken lesions on tubers.",
        "medicine": "Apply Chlorothalonil, Mancozeb, or copper fungicides at the first sign of infection.",
        "care": "Rotate crops; harvest potatoes only when fully mature to avoid skin damage; keep vines dry by drip irrigating."
    },
    "Potato___Late_blight": {
        "plant": "Potato",
        "condition": "Late Blight (Fungal-like Oomycete)",
        "symptoms": "Large, dark water-soaked leaf spots with a white fuzzy mold on the underside during humid weather; rapid rot of tubers.",
        "medicine": "Apply systemic fungicides (e.g., Metalaxyl) or copper-based sprays immediately. This disease spreads extremely fast.",
        "care": "Destroy all infected plants (burn or bury deep); plant only certified disease-free seed potatoes; harvest on dry days."
    },
    "Potato___healthy": {
        "plant": "Potato",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Vibrant green foliage; sturdy stems; healthy growing tubers.",
        "medicine": "No treatment required.",
        "care": "Hill up soil around the potato stems to cover growing tubers from sun exposure; ensure adequate organic matter in soil."
    },
    "Raspberry___healthy": {
        "plant": "Raspberry",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Green, compound leaves; strong upright canes; healthy flower and fruit set.",
        "medicine": "No treatment required.",
        "care": "Prune out spent floricanes (fruiting canes) after harvest; grow on a trellis; keep rows narrow to improve sunlight access."
    },
    "Soybean___healthy": {
        "plant": "Soybean",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Leaves are broad, green, and show no signs of yellowing, rust, or insect damage.",
        "medicine": "No treatment required.",
        "care": "Ensure crop spacing; maintain balanced soil potassium and phosphorus; practice crop rotation with corn/wheat."
    },
    "Squash___Powdery_mildew": {
        "plant": "Squash",
        "condition": "Powdery Mildew (Fungal Infection)",
        "symptoms": "White, talcum powder-like spots covering the leaves and stems; leaves dry up, turn brown, and become brittle.",
        "medicine": "Apply potassium bicarbonate, neem oil, or sulfur-based fungicides.",
        "care": "Plant in full sun; water at the soil level to avoid wetting leaves; prune overcrowded leaves to enhance air flow."
    },
    "Strawberry___Leaf_scorch": {
        "plant": "Strawberry",
        "condition": "Leaf Scorch (Fungal Infection)",
        "symptoms": "Dark purple spots that expand into reddish-purple blotches; leaf dries up, looks scorched, and curls upward.",
        "medicine": "Apply copper-based fungicides or Captan early in the spring.",
        "care": "Rake and destroy old leaves; plant in well-draining soil; avoid over-applying nitrogen fertilizers in spring."
    },
    "Strawberry___healthy": {
        "plant": "Strawberry",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Green, glossy leaves; clear runners; healthy white blooms and clean red strawberries.",
        "medicine": "No treatment required.",
        "care": "Mulch beds with straw to keep fruit off the soil; remove runners to keep plant density controlled; water weekly."
    },
    "Tomato___Bacterial_spot": {
        "plant": "Tomato",
        "condition": "Bacterial Spot (Bacterial Infection)",
        "symptoms": "Small, water-soaked, dark spots on leaves with yellow halos; black, scabby, raised spots on fruit.",
        "medicine": "Spray copper-based fungicides combined with Mancozeb. Avoid chemical resistance by rotating sprays.",
        "care": "Sanitize stakes and cages; irrigate at ground level; pull and destroy volunteer tomato seedlings."
    },
    "Tomato___Early_blight": {
        "plant": "Tomato",
        "condition": "Early Blight (Fungal Infection)",
        "symptoms": "Concentric rings on lower leaves (target spots); leaves turn yellow and die; dark lesions near stem on fruit.",
        "medicine": "Spray Chlorothalonil or copper fungicides every 7-10 days when symptoms start.",
        "care": "Prune lower leaves (up to 12 inches from ground) to stop soil splash; mulch heavily; rotate tomato crops."
    },
    "Tomato___Late_blight": {
        "plant": "Tomato",
        "condition": "Late Blight (Oomycete Fungal-like)",
        "symptoms": "Large, dark gray-green spots on leaves; white fuzzy growths on undersides; greasy, leathery brown patches on tomatoes.",
        "medicine": "Apply copper fungicides or Chlorothalonil immediately. Destroy plants if infection is widespread.",
        "care": "Avoid high-moisture conditions; space plants far apart; do not compost infected plant parts."
    },
    "Tomato___Leaf_Mold": {
        "plant": "Tomato",
        "condition": "Leaf Mold (Fungal Infection)",
        "symptoms": "Pale green or yellow spots on the upper leaf surface; olive-green velvety mold coating on the underside.",
        "medicine": "Apply Chlorothalonil or copper fungicides. Focus spray on leaf undersides.",
        "care": "Increase ventilation in greenhouses; keep relative humidity below 85%; prune lower leaves to improve ventilation."
    },
    "Tomato___Septoria_leaf_spot": {
        "plant": "Tomato",
        "condition": "Septoria Leaf Spot (Fungal Infection)",
        "symptoms": "Numerous small, circular spots with dark borders and tan centers on lower leaves; yellowing and defoliation.",
        "medicine": "Apply Chlorothalonil, Mancozeb, or copper fungicides at the first spot detection.",
        "care": "Mulch soil around plants; prune lower leaves; control weeds (horse nettle, nightshade) which carry the fungus."
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "plant": "Tomato",
        "condition": "Two-Spotted Spider Mite Infestation",
        "symptoms": "Fine white/yellow speckling on leaves; fine silk webbing on stems and leaf undersides; dry, dusty appearance.",
        "medicine": "Spray insecticidal soap, neem oil, or horticultural oils. Release predatory mites (Phytoseiulus persimilis).",
        "care": "Keep plants well-watered (dry dust encourages mites); spray plants with a blast of water to dislodge mites."
    },
    "Tomato___Target_Spot": {
        "plant": "Tomato",
        "condition": "Target Spot (Fungal Infection)",
        "symptoms": "Concentric, target-like spots on leaves; dark pitted spots on tomatoes; severe defoliation starting from canopy base.",
        "medicine": "Apply copper-based fungicides or Chlorothalonil every 7-14 days.",
        "care": "Prune suckers and lower leaves to maximize sunlight and wind penetration; rotate crops annually."
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "plant": "Tomato",
        "condition": "Tomato Yellow Leaf Curl Virus (Virus)",
        "symptoms": "Severe stunting; leaves curl upward and turn pale yellow; flowers fail to form fruit.",
        "medicine": "No chemical cure. Control the vector insect (Whiteflies) using yellow sticky cards, neem oil, or imidacloprid.",
        "care": "Cover plants with fine insect netting; clear weeds around tomatoes; grow virus-resistant hybrid varieties."
    },
    "Tomato___Tomato_mosaic_virus": {
        "plant": "Tomato",
        "condition": "Tomato Mosaic Virus (Virus)",
        "symptoms": "Mottled light and dark green patterns on leaves (mosaic); distorted, fern-like leaves; dry brown streaks inside fruit.",
        "medicine": "No chemical treatment exists. Pull and burn infected plants immediately.",
        "care": "Wash hands with soap and water before handling plants; sanitize all stakes, pots, and tools; buy certified seed."
    },
    "Tomato___healthy": {
        "plant": "Tomato",
        "condition": "Healthy (No Disease Detected)",
        "symptoms": "Leaves are dark green, thick, and flat; stems are sturdy; blossoms and fruits show no signs of rot or decay.",
        "medicine": "No treatment required.",
        "care": "Stake or cage plants to keep leaves off the ground; prune excess suckers; water deep and consistently at the soil level."
    }
}

@st.cache_resource
def load_ai_model():
    # Resolve absolute paths dynamically for portability
    base_dir = os.path.dirname(os.path.abspath(__file__))
    classes_path = os.path.join(base_dir, "classes.json")
    model_path = os.path.join(base_dir, "crop_disease_model.pth")
    
    # Load class indices
    with open(classes_path, "r", encoding="utf-8") as f:
        classes = json.load(f)
        
    # Recreate ResNet18 model structure
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(classes))
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    return model, classes

# Load model & classes
model, classes = load_ai_model()

# Header Section
st.markdown("""
    <div class="hero-container">
        <div class="hero-glow"></div>
        <div class="hero-title">🍃 Smart Crop Disease Detector</div>
        <div class="hero-subtitle">AI Crop Health & Recovery System</div>
    </div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1.2])

with col1:
    with st.container(border=True):
        st.markdown('<div class="section-title">📁 Upload Leaf Image</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload an image of a plant leaf (PNG, JPG, JPEG):", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Leaf Image", use_container_width=True)
            
    if uploaded_file is None:
        with st.container(border=True):
            st.markdown('<div class="section-title">💡 How to Use</div>', unsafe_allow_html=True)
            st.markdown("""
            1. **Take a clear photo** of the affected plant leaf.
            2. **Upload it** using the file uploader above (.jpg, .jpeg, or .png).
            3. **Our AI model** will analyze it and display a recovery plan instantly.
            """)
        
with col2:
    if uploaded_file is not None:
        # Run inference
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(image.convert("RGB")).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probs, 1)
            
        class_name = classes[predicted_idx.item()]
        confidence_score = confidence.item() * 100
        
        db_entry = DISEASE_DB.get(class_name, {
            "plant": "Unknown",
            "condition": class_name.replace("___", " ").replace("_", " "),
            "symptoms": "Symptoms not cataloged.",
            "medicine": "No recommended treatment cataloged.",
            "care": "No recommended care guidelines cataloged."
        })
        
        # Display conditions card with color-coded status
        is_healthy = "healthy" in class_name.lower()
        status_class = "status-healthy" if is_healthy else "status-diseased"
        status_label = "HEALTHY" if is_healthy else "DISEASE DETECTED"
        
        # AI Diagnostics card
        with st.container(border=True):
            st.markdown('<div class="section-title">📋 AI Diagnostics</div>', unsafe_allow_html=True)
            
            c_crop, c_cond = st.columns(2)
            with c_crop:
                st.markdown(f'<div style="font-size: 0.9rem; color: #475569; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">Plant Crop</div><div style="font-size: 1.2rem; color: #0f172a; font-weight: 700; margin-top: 4px;">{db_entry["plant"]}</div>', unsafe_allow_html=True)
            with c_cond:
                st.markdown(f'<div style="font-size: 0.9rem; color: #475569; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">Detected Condition</div><div style="font-size: 1.2rem; color: #0f172a; font-weight: 700; margin-top: 4px;">{db_entry["condition"]}</div>', unsafe_allow_html=True)
            
            st.markdown(f'<div style="margin-top: 15px;"><span class="status-badge {status_class}">{status_label}</span></div>', unsafe_allow_html=True)
            
            st.markdown(f'<div style="margin-top: 15px; font-weight: 600; font-size: 0.95rem; color: #1e293b; display: flex; justify-content: space-between;"><span>Model Confidence</span><span>{confidence_score:.2f}%</span></div>', unsafe_allow_html=True)
            st.progress(confidence_score / 100.0)

        # Treatment & Recovery Plan card
        with st.container(border=True):
            st.markdown('<div class="section-title">🩺 Treatment & Recovery Plan</div>', unsafe_allow_html=True)
            
            st.info(f"**🔍 Observed Symptoms**\n\n{db_entry['symptoms']}")
            st.warning(f"**💊 Recommended Medicine / Treatment**\n\n{db_entry['medicine']}")
            st.success(f"**🛡️ Preventive Care & Cultural Practices**\n\n{db_entry['care']}")
        
    else:
        with st.container(border=True):
            st.markdown("""
                <div style="text-align: center; padding: 50px 30px;">
                    <div style="font-size: 3.5rem; margin-bottom: 20px; filter: drop-shadow(0 0 10px rgba(16, 185, 129, 0.25));">🔍</div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: #0f172a; margin-bottom: 12px;">Awaiting Leaf Image</div>
                    <p style="color: #475569; font-size: 0.95rem; line-height: 1.6; margin: 0 auto; max-width: 380px;">
                        Upload a plant leaf image in the left panel. The AI will analyze the leaf structure, identify potential infections, and generate a customized recovery plan.
                    </p>
                </div>
            """, unsafe_allow_html=True)

