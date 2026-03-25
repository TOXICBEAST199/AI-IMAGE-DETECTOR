import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from PIL.ExifTags import TAGS

# --- 1. UI CONFIGURATION ---
st.set_page_config(page_title="AI IMAGE DETECTOR", page_icon="🛡️", layout="centered")

st.markdown("""<style>
.stApp{background:radial-gradient(circle at top,#0f172a 0%,#0b0f19 55%,#070a12 100%)}
.block-container{padding-top:3rem;padding-bottom:3rem;max-width:900px}

/* GOD-TIER TITLE UI */
.main-title{
    text-align:center;
    font-size:62px;
    font-weight:900;
    background:linear-gradient(90deg, #60a5fa, #c084fc);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    margin-bottom:0px;
    letter-spacing:-2px;
}
.subtext{
    text-align:center;
    color:#94a3b8;
    font-size:14px;
    font-weight:700;
    letter-spacing:2px;
    margin-bottom:35px;
    text-transform:uppercase;
}

.card{background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.10);border-radius:16px;padding:24px}
.badge{display:inline-block;padding:10px 18px;border-radius:999px;font-weight:700;font-size:16px;margin-top:15px}
.badge-real{background:rgba(34,197,94,0.15);border:1px solid rgba(34,197,94,0.35);color:#86efac}
.badge-fake{background:rgba(239,68,68,0.15);border:1px solid rgba(239,68,68,0.35);color:#fca5a5}
.conf{color:#f8fafc;font-weight:600;font-size:18px;margin-top:10px}

/* TECHNICAL FOOTER */
.footer-text{
    text-align:center;
    color:rgba(148,163,184,0.5);
    font-size:16px;
    margin-top:60px;
    line-height:1.8;
    border-top: 1px solid rgba(255,255,255,0.1);
    padding-top: 20px;
}

#MainMenu{visibility:hidden}footer{visibility:hidden}header{visibility:hidden}
</style>""", unsafe_allow_html=True)

# --- 2. MODEL ARCHITECTURE ---
class DeepShieldNet(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

# --- 3. METADATA ANALYSIS ---
def analyze_exif(img):
    signals = []
    score = 0
    try:
        exif_raw = img._getexif()
    except:
        exif_raw = None
    if exif_raw is None:
        score -= 2
    else:
        exif = {TAGS.get(k, k): v for k, v in exif_raw.items()}
        if 'Make' in exif or 'Model' in exif:
            signals.append(f"✅ Camera: {exif.get('Make','')} {exif.get('Model','')}")
            score += 3
        if 'DateTimeOriginal' in exif:
            signals.append(f"✅ Timestamp: {exif['DateTimeOriginal']}")
            score += 2
        if 'Software' in exif:
            signals.append(f"⚠️ Edited with: {exif['Software']}")
            score -= 1
    return signals, score

# --- 4. MODEL LOADING (SAFEGUARDED) ---
@st.cache_resource
def load_model():
    ckpt = torch.load('deep_shield_best.pth', map_location='cpu')
    model = DeepShieldNet()
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    idx_to_class = {v: k for k, v in ckpt['class_to_idx'].items()}
    cfg = ckpt['transform_config']
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg['mean'], std=cfg['std']),
    ])
    return model, idx_to_class, transform

# --- 5. MAIN LOGIC ---
st.markdown('<div class="main-title">AI IMAGE DETECTOR</div>', unsafe_allow_html=True)
st.markdown('<div class="subtext">5.3M NEURAL PARAMETERS | TRAINED ON 93,654 IMAGES | *94.98% ACCURACY</div>', unsafe_allow_html=True)

try:
    model, idx_to_class, transform = load_model()

    st.markdown('<div class="card">', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload any Image", type=["jpg","jpeg","png"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns(2)

        with col1:
            st.image(img, use_container_width=True)

        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)
            conf, pred_idx = torch.max(probs, dim=1)

        pred_idx = pred_idx.item()
        label_key = idx_to_class[pred_idx]
        conf_pct = conf.item() * 100
        is_ai_pred = 'real' not in label_key.lower()

        exif_signals, exif_score = analyze_exif(img)

        meta_fake_prob = 1.0 if exif_score <= -2 else (0.0 if exif_score >= 3 else 0.5)
        fake_idx = next(k for k, v in idx_to_class.items() if 'real' not in v.lower())
        ai_fake_prob = probs[0][fake_idx].item()
        combined_score = (ai_fake_prob * 0.70) + (meta_fake_prob * 0.30)

        if combined_score > 0.65:
            final_label, badge_cls = "⚠️ AI-GENERATED", "badge-fake"
        elif combined_score < 0.35:
            final_label, badge_cls = "✅ REAL", "badge-real"
        else:
            final_label, badge_cls = "🤔 UNCERTAIN", "badge-fake"

        with col2:
            st.markdown(f'<div class="badge {badge_cls}">{final_label}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="conf">Confidence: {conf_pct:.1f}%</div>', unsafe_allow_html=True)
            st.progress(combined_score)
            
            if is_ai_pred:
                risk = "🔴 HIGH RISK" if conf_pct >= 85 else "🟠 MEDIUM RISK"
            else:
                risk = "🟢 LIKELY REAL" if conf_pct >= 85 else "🟡 PROBABLY REAL"
            
            st.markdown(f"**Risk Profile:** {risk}")
            
            real_i = next(k for k,v in idx_to_class.items() if 'real' in v.lower())
            fake_i = next(k for k,v in idx_to_class.items() if 'real' not in v.lower())
            st.markdown(f"**Real:** `{probs[0][real_i]*100:.1f}%` | **AI:** `{probs[0][fake_i]*100:.1f}%` ")

        if exif_signals:
            st.markdown("---")
            for signal in exif_signals:
                st.markdown(signal)

    st.markdown('</div>', unsafe_allow_html=True)

except FileNotFoundError:
    st.error("Model file 'deep_shield_best.pth' not found.")
except Exception as e:
    st.error(f"Error: {e}")

# --- 6. FINAL "NEURAL BREADTH" FOOTER ---
st.markdown("""
<style>
    .pro-footer {
        margin-top: 80px;
        padding-top: 30px;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        text-align: center;
    }
    .engine-brand {
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
        font-size: 16px;
        letter-spacing: 4px;
        font-weight: 800;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .engine-brand strong {
        color: #60a5fa;
        text-shadow: 0 0 15px rgba(96, 165, 250, 0.3);
    }
    .spec-row {
        color: #94a3b8;
        font-size: 12px;
        letter-spacing: 2px;
        font-weight: 600;
        text-transform: uppercase;
    }
    .spec-divider {
        color: rgba(96, 165, 250, 0.4);
        margin: 0 15px;
    }
</style>

<div class="pro-footer">
    <div class="engine-brand">
        POWERED BY <strong>EFFICIENTNET-B0</strong>
    </div>
    <div class="spec-row">
        TRAINED ON GOOGLE COLAB T4 GPU
    </div>
</div>
""", unsafe_allow_html=True)