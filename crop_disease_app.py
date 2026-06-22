import os
import sys
import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import transforms, models

# --- TYPOGRAPHY & DESIGN SYSTEM ---
THEMES = {
    "dark": {
        "bg_main": "#0F172A",
        "bg_card": "#1E293B",
        "bg_box": "#0F172A",
        "accent_green": "#10B981",
        "accent_red": "#EF4444",
        "text_white": "#F8FAFC",
        "text_muted": "#94A3B8",
        "text_green": "#34D399",
        "border_color": "#334155",
        "border_symptoms": "#38bdf8",
        "border_medicine": "#f59e0b",
        "text_symptoms": "#38bdf8",
        "text_medicine": "#f59e0b"
    },
    "light": {
        "bg_main": "#F8FAFC",
        "bg_card": "#FFFFFF",
        "bg_box": "#F1F5F9",
        "accent_green": "#059669",
        "accent_red": "#DC2626",
        "text_white": "#0F172A",
        "text_muted": "#475569",
        "text_green": "#059669",
        "border_color": "#E2E8F0",
        "border_symptoms": "#0284c7",
        "border_medicine": "#D97706",
        "text_symptoms": "#0284c7",
        "text_medicine": "#D97706"
    }
}

# Initial default values (pointing to light theme)
BG_MAIN = THEMES["light"]["bg_main"]
BG_CARD = THEMES["light"]["bg_card"]
BG_BOX = THEMES["light"]["bg_box"]
ACCENT_GREEN = THEMES["light"]["accent_green"]
ACCENT_RED = THEMES["light"]["accent_red"]
TEXT_WHITE = THEMES["light"]["text_white"]
TEXT_MUTED = THEMES["light"]["text_muted"]
TEXT_GREEN = THEMES["light"]["text_green"]
BORDER_COLOR = THEMES["light"]["border_color"]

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

class CropDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Crop Disease Detector & Care Advisor")
        self.root.geometry("1050x700")
        self.current_theme = "light"
        self.predicted_class_name = None
        self.uploaded_image_path = None
        
        self.root.configure(bg=BG_MAIN)
        
        # Load AI Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = []
        self.model = None
        self.load_model()
        
        # UI Styling Setup
        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("TProgressbar", thickness=8, troughcolor=BG_CARD, background=ACCENT_GREEN)
        
        self.build_ui()
        self.update_theme()
        
    def load_model(self):
        try:
            # Resolve absolute paths dynamically for portability
            base_dir = os.path.dirname(os.path.abspath(__file__))
            classes_path = os.path.join(base_dir, "classes.json")
            model_path = os.path.join(base_dir, "crop_disease_model.pth")
            
            # Load classes
            with open(classes_path, "r", encoding="utf-8") as f:
                self.classes = json.load(f)
                
            # Load ResNet18 structure
            self.model = models.resnet18(pretrained=False)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, len(self.classes))
            
            # Load trained weights
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model = self.model.to(self.device)
            self.model.eval()
            print("Model weights loaded successfully.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load AI Model: {e}\nMake sure 'crop_disease_model.pth' and 'classes.json' are in the same folder.")
            sys.exit(1)
            
    def build_ui(self):
        # 1. Header Banner
        self.header = tk.Frame(self.root, bg=BG_CARD, height=80, bd=0, highlightthickness=0)
        self.header.pack(fill="x", side="top")
        
        self.title_label = tk.Label(self.header, text="🍃 SMART CROP DISEASE DETECTOR", font=("Segoe UI", 18, "bold"), fg=TEXT_WHITE, bg=BG_CARD)
        self.title_label.pack(side="left", padx=25, pady=20)
        
        self.subtitle_label = tk.Label(self.header, text="AI Care Advisor System", font=("Segoe UI", 10, "italic"), fg=TEXT_MUTED, bg=BG_CARD)
        self.subtitle_label.pack(side="left", pady=25)
        
        self.status_label = tk.Label(self.header, text=f"Device: {self.device.type.upper()}", font=("Segoe UI", 9, "bold"), fg=ACCENT_GREEN, bg=BG_CARD, bd=1, relief="solid", padx=8, pady=3)
        self.status_label.pack(side="right", padx=25, pady=20)
        
        # Main content area splitter
        self.content = tk.Frame(self.root, bg=BG_MAIN)
        self.content.pack(fill="both", expand=True, padx=25, pady=25)
        
        # 2. Left Column (Upload and Preview Frame)
        self.left_panel = tk.Frame(self.content, bg=BG_MAIN, width=440)
        self.left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Image Preview Card
        self.preview_frame = tk.Frame(self.left_panel, bg=BG_CARD, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        self.preview_frame.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=0.78)
        
        self.preview_label = tk.Label(self.preview_frame, text="Drag & Drop or Click to Upload Leaf Image\n\n(Supports JPG, PNG)", font=("Segoe UI", 11), fg=TEXT_MUTED, bg=BG_CARD)
        self.preview_label.place(relx=0.5, rely=0.5, anchor="center")
        
        # Upload Button
        self.upload_btn = tk.Button(self.left_panel, text="📁 UPLOAD LEAF IMAGE", font=("Segoe UI", 11, "bold"), fg=TEXT_WHITE, bg=ACCENT_GREEN, activebackground="#059669", activeforeground=TEXT_WHITE, relief="flat", bd=0, command=self.upload_image, cursor="hand2")
        self.upload_btn.place(relx=0.0, rely=0.82, relwidth=1.0, relheight=0.15)
        
        # Bind hover micro-animations
        self.upload_btn.bind("<Enter>", lambda e: self.upload_btn.configure(bg="#059669"))
        self.upload_btn.bind("<Leave>", lambda e: self.upload_btn.configure(bg=ACCENT_GREEN))
        
        # 3. Right Column (Diagnosis Result Card)
        self.right_panel = tk.Frame(self.content, bg=BG_MAIN)
        self.right_panel.pack(side="right", fill="both", expand=True, padx=(20, 0))
        
        # Diagnosis Header Label
        self.diag_title = tk.Label(self.right_panel, text="DIAGNOSIS REPORT & RECOVERY PLAN", font=("Segoe UI", 12, "bold"), fg=TEXT_WHITE, bg=BG_MAIN)
        self.diag_title.pack(anchor="w", pady=(0, 10))
        
        self.report_card = tk.Frame(self.right_panel, bg=BG_CARD, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        self.report_card.pack(fill="both", expand=True)
        
        # Result Labels inside report card
        self.lbl_crop = tk.Label(self.report_card, text="Plant Type: --", font=("Segoe UI", 12, "bold"), fg=TEXT_WHITE, bg=BG_CARD)
        self.lbl_crop.pack(anchor="w", padx=20, pady=(20, 5))
        
        self.lbl_condition = tk.Label(self.report_card, text="Condition: --", font=("Segoe UI", 12, "bold"), fg=TEXT_WHITE, bg=BG_CARD)
        self.lbl_condition.pack(anchor="w", padx=20, pady=5)
        
        # Confidence bar frame
        self.conf_frame = tk.Frame(self.report_card, bg=BG_CARD)
        self.conf_frame.pack(fill="x", padx=20, pady=5)
        
        self.lbl_confidence = tk.Label(self.conf_frame, text="Confidence Score: 0%", font=("Segoe UI", 10), fg=TEXT_MUTED, bg=BG_CARD)
        self.lbl_confidence.pack(side="left")
        
        self.progress_bar = ttk.Progressbar(self.report_card, orient="horizontal", mode="determinate")
        self.progress_bar.pack(fill="x", padx=20, pady=(0, 15))
        
        # Separator line
        self.sep = tk.Frame(self.report_card, bg=BORDER_COLOR, height=1)
        self.sep.pack(fill="x", padx=20, pady=10)
        
        # Symptoms, Medicine and Care Notebook / Labels
        self.details_frame = tk.Frame(self.report_card, bg=BG_CARD)
        self.details_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        
        # Symptoms Section Box (Cyan border)
        self.sym_card = tk.Frame(self.details_frame, bg=BG_BOX, highlightthickness=1, highlightbackground="#38bdf8")
        self.sym_card.pack(fill="x", pady=6, ipady=4)
        
        self.lbl_sym_header = tk.Label(self.sym_card, text="🔍 Observed Symptoms", font=("Segoe UI", 10, "bold"), fg="#38bdf8", bg=BG_BOX)
        self.lbl_sym_header.pack(anchor="w", padx=12, pady=(6, 2))
        
        self.txt_symptoms = tk.Label(self.sym_card, text="Upload an image to identify plant symptoms.", font=("Segoe UI", 10), fg=TEXT_MUTED, bg=BG_BOX, justify="left", wraplength=480, anchor="w")
        self.txt_symptoms.pack(anchor="w", padx=12, pady=(0, 6))
        
        # Medicine Section Box (Orange border)
        self.med_card = tk.Frame(self.details_frame, bg=BG_BOX, highlightthickness=1, highlightbackground="#f59e0b")
        self.med_card.pack(fill="x", pady=6, ipady=4)
        
        self.lbl_med_header = tk.Label(self.med_card, text="💊 Recommended Medicine / Treatment", font=("Segoe UI", 10, "bold"), fg="#f59e0b", bg=BG_BOX)
        self.lbl_med_header.pack(anchor="w", padx=12, pady=(6, 2))
        
        self.txt_medicine = tk.Label(self.med_card, text="Upload an image to see medical/chemical treatment actions.", font=("Segoe UI", 10), fg=TEXT_MUTED, bg=BG_BOX, justify="left", wraplength=480, anchor="w")
        self.txt_medicine.pack(anchor="w", padx=12, pady=(0, 6))
        
        # Care Section Box (Green border)
        self.care_card = tk.Frame(self.details_frame, bg=BG_BOX, highlightthickness=1, highlightbackground=ACCENT_GREEN)
        self.care_card.pack(fill="x", pady=6, ipady=4)
        
        self.lbl_care_header = tk.Label(self.care_card, text="🛡️ Preventive Care & Cultural Practices", font=("Segoe UI", 10, "bold"), fg=ACCENT_GREEN, bg=BG_BOX)
        self.lbl_care_header.pack(anchor="w", padx=12, pady=(6, 2))
        
        self.txt_care = tk.Label(self.care_card, text="Upload an image to see preventive agricultural guidelines.", font=("Segoe UI", 10), fg=TEXT_MUTED, bg=BG_BOX, justify="left", wraplength=480, anchor="w")
        self.txt_care.pack(anchor="w", padx=12, pady=(0, 6))
        
    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp")])
        if not file_path:
            return
            
        self.uploaded_image_path = file_path
        
        # Render image preview
        img = Image.open(file_path)
        # Resize maintaining aspect ratio to fit inside frame
        preview_width = 440
        preview_height = 420
        img.thumbnail((preview_width, preview_height), Image.Resampling.LANCZOS)
        
        self.photo = ImageTk.PhotoImage(img)
        self.preview_label.configure(image=self.photo, text="")
        
        # Run AI Inference
        self.run_inference(file_path)
        
    def run_inference(self, file_path):
        try:
            # Transform image for model input
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            image = Image.open(file_path).convert('RGB')
            tensor = transform(image).unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(tensor)
                probs = torch.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probs, 1)
                
            class_name = self.classes[predicted_idx.item()]
            self.predicted_class_name = class_name
            confidence_score = confidence.item() * 100
            
            # Update UI components
            db_entry = DISEASE_DB.get(class_name, {
                "plant": "Unknown",
                "condition": class_name.replace("___", " ").replace("_", " "),
                "symptoms": "Symptoms not cataloged.",
                "medicine": "No recommended treatment cataloged.",
                "care": "No recommended care guidelines cataloged."
            })
            
            theme = THEMES[self.current_theme]
            
            # Highlight healthy/diseased color
            if "healthy" in class_name.lower():
                self.lbl_condition.configure(fg=theme["text_green"])
            else:
                self.lbl_condition.configure(fg=theme["accent_red"])
                
            self.lbl_crop.configure(text=f"Plant Crop: {db_entry['plant']}")
            self.lbl_condition.configure(text=f"Condition: {db_entry['condition']}")
            self.lbl_confidence.configure(text=f"Confidence Score: {confidence_score:.2f}%")
            self.progress_bar["value"] = confidence_score
            
            # Update Details
            self.txt_symptoms.configure(text=db_entry["symptoms"], fg=theme["text_white"])
            self.txt_medicine.configure(text=db_entry["medicine"], fg=theme["text_white"])
            self.txt_care.configure(text=db_entry["care"], fg=theme["text_white"])
            
        except Exception as e:
            messagebox.showerror("Inference Error", f"Failed to analyze image: {e}")

    def toggle_theme(self):
        # Disabled theme toggling, always use light theme
        self.current_theme = "light"
        self.update_theme()
        
    def update_theme(self):
        theme = THEMES[self.current_theme]
        
        # Update colors on root
        self.root.configure(bg=theme["bg_main"])
        
        # Header widgets
        self.header.configure(bg=theme["bg_card"])
        self.title_label.configure(fg=theme["text_white"], bg=theme["bg_card"])
        self.subtitle_label.configure(fg=theme["text_muted"], bg=theme["bg_card"])
        self.status_label.configure(fg=theme["accent_green"], bg=theme["bg_card"], highlightbackground=theme["border_color"])
        
        # Content frame & columns
        self.content.configure(bg=theme["bg_main"])
        self.left_panel.configure(bg=theme["bg_main"])
        self.right_panel.configure(bg=theme["bg_main"])
        
        # Preview Card
        self.preview_frame.configure(bg=theme["bg_card"], highlightbackground=theme["border_color"])
        self.preview_label.configure(bg=theme["bg_card"])
        if not self.uploaded_image_path:
            self.preview_label.configure(fg=theme["text_muted"])
        else:
            self.preview_label.configure(fg=theme["text_white"])
            
        self.upload_btn.configure(bg=theme["accent_green"], activebackground="#059669")
        
        # Diagnosis Results Card
        self.diag_title.configure(fg=theme["text_white"], bg=theme["bg_main"])
        self.report_card.configure(bg=theme["bg_card"], highlightbackground=theme["border_color"])
        self.lbl_crop.configure(fg=theme["text_white"], bg=theme["bg_card"])
        
        # Condition color depends on state
        if self.predicted_class_name:
            if "healthy" in self.predicted_class_name.lower():
                self.lbl_condition.configure(fg=theme["text_green"], bg=theme["bg_card"])
            else:
                self.lbl_condition.configure(fg=theme["accent_red"], bg=theme["bg_card"])
        else:
            self.lbl_condition.configure(fg=theme["text_white"], bg=theme["bg_card"])
            
        self.conf_frame.configure(bg=theme["bg_card"])
        self.lbl_confidence.configure(fg=theme["text_muted"], bg=theme["bg_card"])
        self.sep.configure(bg=theme["border_color"])
        self.details_frame.configure(bg=theme["bg_card"])
        
        # Progress Bar style update
        self.style.configure("TProgressbar", troughcolor=theme["bg_card"], background=theme["accent_green"])
        
        # Symptoms, Medicine, Care boxes
        self.sym_card.configure(bg=theme["bg_box"], highlightbackground=theme["border_symptoms"])
        self.lbl_sym_header.configure(fg=theme["text_symptoms"], bg=theme["bg_box"])
        self.txt_symptoms.configure(bg=theme["bg_box"])
        
        self.med_card.configure(bg=theme["bg_box"], highlightbackground=theme["border_medicine"])
        self.lbl_med_header.configure(fg=theme["text_medicine"], bg=theme["bg_box"])
        self.txt_medicine.configure(bg=theme["bg_box"])
        
        self.care_card.configure(bg=theme["bg_box"], highlightbackground=theme["accent_green"])
        self.lbl_care_header.configure(fg=theme["accent_green"], bg=theme["bg_box"])
        self.txt_care.configure(bg=theme["bg_box"])
        
        # Text colors: if prediction exists, use text_white, else text_muted
        if self.predicted_class_name:
            active_fg = theme["text_white"]
        else:
            active_fg = theme["text_muted"]
            
        self.txt_symptoms.configure(fg=active_fg)
        self.txt_medicine.configure(fg=active_fg)
        self.txt_care.configure(fg=active_fg)

if __name__ == "__main__":
    root = tk.Tk()
    app = CropDiseaseApp(root)
    root.mainloop()
