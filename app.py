"""Streamlit app: upload a chest X-ray -> disease prediction + lung-region colour map (English / Arabic).

Run:  streamlit run app.py
Optional URL parameters: ?sample=covid|lung_opacity|normal|viral_pneumonia  &lang=en|ar
"""
import io
import os
import re
from html import escape

import numpy as np
import streamlit as st
import torch
from PIL import Image

from dataset import load_config
from model import load_model
from gradcam import Explainer
from colorize import LungSegmenter, analyze, RED, YELLOW, GREEN
from disease_info import INFO, SOURCES, CLASS_ORDER

st.set_page_config(page_title="Chest X-ray Lung Disease Detection", page_icon="🫁", layout="wide")
cfg = load_config("config.yaml")
GITHUB_URL = "https://github.com/rigelrioangel-sudo/lung-disease-xray-cnn"
SAMPLES = {  # key -> (file, model class)
    "covid": ("samples/covid.png", "COVID"),
    "viral_pneumonia": ("samples/viral_pneumonia.png", "Viral Pneumonia"),
    "lung_opacity": ("samples/lung_opacity.png", "Lung_Opacity"),
    "normal": ("samples/normal.png", "Normal"),
}

# ----------------------------------------------------------------- UI text
T = {
    "en": {
        "title": "Lung Disease Detection in Chest X-rays",
        "subtitle": "Upload a chest X-ray: a deep-learning model predicts COVID-19, viral pneumonia, lung opacity or "
                    "normal, and highlights the lung regions it found suspicious.",
        "disclaimer": "<b>Research tool — not a medical diagnosis.</b> This is a student project for education only. "
                      "Do not use it to make health decisions; always consult a qualified doctor.",
        "upload": "Upload a chest X-ray (PNG or JPG, frontal view)",
        "or_sample": "No X-ray at hand? Try a sample image from the test set:",
        "analyzing": "Analyzing the X-ray…",
        "start": "Upload an image or pick a sample above to see the result.",
        "source_sample": "Sample image — true label: {}",
        "prediction": "Prediction",
        "probability": "Probability",
        "any_disease": "Probability of any disease (1 − P(Normal))",
        "conf": {"high": "High confidence", "mid": "Moderate confidence", "low": "Low confidence"},
        "original": "Original X-ray",
        "colored": "Lung regions",
        "legend": [("Diseased", RED), ("Possibly diseased", YELLOW), ("Healthy", GREEN)],
        "area": "Share of lung area",
        "all_probs": "Probabilities for all classes",
        "mask_warn": "Lung segmentation may be unreliable: the detected lungs cover {:.0%} of the image "
                     "(expected 10–60%). The image may be cropped, rotated or not a standard chest X-ray.",
        "about_result": "About this result: {}",
        "what": "What is it?", "xray": "Typical chest X-ray appearance", "symptoms": "Common symptoms",
        "doctor": "When to see a doctor",
        "other": "Learn about the other classes",
        "sources": "Sources",
        "sources_note": "Information is simplified for education and contains no treatment advice.",
        "sb_about": "About the project",
        "sb_about_text": "A graduation project on **detecting and localizing lung diseases in chest X-rays** with a "
                         "convolutional neural network. Trained on the public COVID-19 Radiography Database "
                         "(21,165 images).",
        "sb_model": "Model",
        "sb_model_text": "- **DenseNet121** (ImageNet-pretrained, fine-tuned)\n- **95.18 %** test accuracy "
                         "(3,175 unseen images)\n- Macro AUC **0.993**\n- Localization: **Grad-CAM** inside a lung "
                         "mask from **TorchXRayVision**",
        "sb_colors": "How the colours work",
        "sb_colors_text": "Grad-CAM shows where the model looked. Inside the lungs it is scaled 0–1:\n"
                          "- 🔴 **Red** ≥ 0.6 — diseased\n- 🟡 **Yellow** 0.3–0.6 — possibly diseased\n"
                          "- 🟢 **Green** < 0.3 — healthy\n\nIf the prediction is **Normal**, the whole lung is green.",
        "sb_code": "Source code on GitHub",
        "no_model": "Model file not found at `{}`.",
    },
    "ar": {
        "title": "كشف أمراض الرئة في صور الأشعة السينية للصدر",
        "subtitle": "ارفع صورة أشعة للصدر: يتنبأ نموذج تعلّم عميق بكوفيد-19 أو الالتهاب الرئوي الفيروسي أو العتامة "
                    "الرئوية أو الحالة الطبيعية، ويُبرز مناطق الرئة التي وجدها مشتبهًا بها.",
        "disclaimer": "<b>أداة بحثية — وليست تشخيصًا طبيًا.</b> هذا مشروع طلابي لأغراض تعليمية فقط. لا تعتمد عليه في "
                      "اتخاذ قرارات صحية، واستشر طبيبًا مختصًا دائمًا.",
        "upload": "ارفع صورة أشعة للصدر (PNG أو JPG، منظر أمامي)",
        "or_sample": "ليست لديك صورة أشعة؟ جرّب صورة نموذجية من بيانات الاختبار:",
        "analyzing": "جارٍ تحليل الصورة…",
        "start": "ارفع صورة أو اختر صورة نموذجية بالأعلى لعرض النتيجة.",
        "source_sample": "صورة نموذجية — التصنيف الحقيقي: {}",
        "prediction": "النتيجة المتوقعة",
        "probability": "الاحتمالية",
        "any_disease": "احتمالية وجود أي مرض (1 − احتمالية الحالة الطبيعية)",
        "conf": {"high": "ثقة عالية", "mid": "ثقة متوسطة", "low": "ثقة منخفضة"},
        "original": "صورة الأشعة الأصلية",
        "colored": "مناطق الرئة",
        "legend": [("مصابة", RED), ("يُحتمل إصابتها", YELLOW), ("سليمة", GREEN)],
        "area": "نسبة مساحة الرئة",
        "all_probs": "الاحتمالات لجميع الفئات",
        "mask_warn": "قد يكون تحديد الرئتين غير دقيق: تغطي الرئتان المكتشفتان {:.0%} من الصورة (المتوقع 10–60%). "
                     "قد تكون الصورة مقصوصة أو مائلة أو ليست أشعة صدر قياسية.",
        "about_result": "عن هذه النتيجة: {}",
        "what": "ما هو؟", "xray": "المظهر المعتاد في أشعة الصدر", "symptoms": "الأعراض الشائعة",
        "doctor": "متى تراجع الطبيب",
        "other": "تعرّف على الفئات الأخرى",
        "sources": "المصادر",
        "sources_note": "المعلومات مبسّطة لأغراض تعليمية ولا تتضمن أي نصائح علاجية.",
        "sb_about": "عن المشروع",
        "sb_about_text": "مشروع تخرج حول **كشف أمراض الرئة وتحديد مواضعها في صور أشعة الصدر** باستخدام شبكة عصبية "
                         "التفافية. تم التدريب على قاعدة بيانات COVID-19 Radiography العامة (21,165 صورة).",
        "sb_model": "النموذج",
        "sb_model_text": "- **DenseNet121** (مُدرَّب مسبقًا على ImageNet ثم مُعاد ضبطه)\n- دقة **95.18%** على بيانات "
                         "الاختبار (3,175 صورة لم يرها النموذج)\n- متوسط AUC **0.993**\n- تحديد المواضع: **Grad-CAM** "
                         "داخل قناع الرئة من **TorchXRayVision**",
        "sb_colors": "كيف تعمل الألوان",
        "sb_colors_text": "يُظهر Grad-CAM المناطق التي ركّز عليها النموذج، ويُقاس داخل الرئتين من 0 إلى 1:\n"
                          "- 🔴 **أحمر** ≥ 0.6 — مصابة\n- 🟡 **أصفر** 0.3–0.6 — يُحتمل إصابتها\n"
                          "- 🟢 **أخضر** < 0.3 — سليمة\n\nإذا كانت النتيجة **طبيعي**، تُلوَّن الرئة كلها بالأخضر.",
        "sb_code": "الشيفرة المصدرية على GitHub",
        "no_model": "لم يتم العثور على ملف النموذج في `{}`.",
    },
}

# ----------------------------------------------------------------- styles
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Noto+Sans+Arabic:wght@400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', 'Noto Sans Arabic', sans-serif; }
.block-container { max-width: 1150px; padding-top: 3.2rem; }
.rtl { direction: rtl; text-align: right; font-family: 'Noto Sans Arabic', 'Inter', sans-serif; }
.hero { background: linear-gradient(135deg, #0E7490 0%, #155E75 60%, #134E4A 100%); color: #fff;
        padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1rem; }
.hero h1 { color: #fff; font-size: 1.85rem; margin: 0 0 .35rem 0; line-height: 1.25; }
.hero p { margin: 0; opacity: .92; font-size: 1.02rem; }
.disclaimer { background: #FFF7E6; border: 1px solid #F5C26B; color: #5B4210; padding: .75rem 1rem;
              border-radius: 12px; margin-bottom: 1.2rem; font-size: .95rem; }
.card { background: #fff; border: 1px solid #DCE7EC; border-radius: 16px; padding: 1.1rem 1.3rem;
        box-shadow: 0 1px 3px rgba(15, 50, 70, .06); margin-bottom: 1rem; }
.result { border-inline-start: 8px solid var(--accent); }
.result .label { color: #5B6B7A; font-size: .85rem; text-transform: uppercase; letter-spacing: .04em; }
.result .name { font-size: 1.9rem; font-weight: 700; color: var(--accent); line-height: 1.2; }
.result .prob { font-size: 1.15rem; font-weight: 600; margin-top: .15rem; }
.badge { display: inline-block; padding: .22rem .7rem; border-radius: 999px; font-size: .85rem;
         font-weight: 600; margin-top: .45rem; }
.muted { color: #5B6B7A; font-size: .9rem; }
.bar-row { margin: .45rem 0; }
.bar-head { display: flex; justify-content: space-between; font-size: .95rem; margin-bottom: .2rem; }
.bar-bg { background: #E6EEF2; border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.legend { display: flex; flex-wrap: wrap; gap: .9rem; margin: .4rem 0 .2rem 0; font-size: .92rem; }
.legend span.sw { display: inline-block; width: 14px; height: 14px; border-radius: 4px; margin-inline-end: .35rem;
                  vertical-align: -2px; }
.info h4 { margin: .8rem 0 .25rem 0; color: #0E7490; font-size: 1.02rem; }
.info ul { margin: .2rem 0 .2rem 1.2rem; padding: 0; }
.rtl.info ul { margin: .2rem 1.2rem .2rem 0; }
.img-cap { text-align: center; font-weight: 600; margin-bottom: .3rem; }
@media (max-width: 640px) {
  .block-container { padding: 3.6rem .8rem 1rem .8rem; }
  .hero { padding: 1rem 1.1rem; } .hero h1 { font-size: 1.35rem; } .hero p { font-size: .95rem; }
  .result .name { font-size: 1.5rem; }
}
</style>
""", unsafe_allow_html=True)


def html(block, lang, cls=""):
    """Render an HTML block, right-to-left for Arabic."""
    rtl = " rtl" if lang == "ar" else ""
    st.markdown(f'<div class="{cls}{rtl}">{block}</div>', unsafe_allow_html=True)


def md_bold(text):
    """**bold** -> <b>bold</b> for text placed inside HTML blocks."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))


# ----------------------------------------------------------------- models (cached)
@st.cache_resource(show_spinner=False)
def load_models(ckpt_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(ckpt_path, device)
    explainer = Explainer(model, ckpt["classes"], ckpt["image_size"], device)
    segmenter = LungSegmenter(cfg.get("lung_mask_threshold", 0.5), device)
    return explainer, segmenter, ckpt


@st.cache_data(show_spinner=False, max_entries=32)
def run_analysis(image_bytes):
    """Cached per image, so switching language does not re-run the models."""
    explainer, segmenter, _ = load_models(cfg["checkpoint"])
    gray = np.array(Image.open(io.BytesIO(image_bytes)).convert("L"))
    probs, colored, info = analyze(gray, explainer, segmenter, cfg)
    return gray, probs, colored, info


# ----------------------------------------------------------------- state & language
if "init" not in st.session_state:  # first visit: honour ?lang= and ?sample= URL parameters
    st.session_state.init = True
    qp = st.query_params
    st.session_state.lang_choice = "العربية" if qp.get("lang") == "ar" else "English"
    st.session_state.source = f"sample:{qp['sample']}" if qp.get("sample") in SAMPLES else None

top_l, top_r = st.columns([5, 2])
with top_r:
    st.segmented_control("Language / اللغة", ["English", "العربية"], key="lang_choice",
                         label_visibility="collapsed")
lang = "ar" if st.session_state.get("lang_choice") == "العربية" else "en"
t, info_txt = T[lang], INFO[lang]

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    for head, body in [("sb_about", "sb_about_text"), ("sb_model", "sb_model_text"), ("sb_colors", "sb_colors_text")]:
        if lang == "ar":
            html(f"<h3>{t[head]}</h3>", lang)
            st.markdown(f'<div class="rtl">\n\n{t[body]}\n\n</div>', unsafe_allow_html=True)
        else:
            st.subheader(t[head]); st.markdown(t[body])
    st.markdown(f"[{t['sb_code']}]({GITHUB_URL})")

# ----------------------------------------------------------------- header + disclaimer
html(f'<div class="hero"><h1>🫁 {t["title"]}</h1><p>{t["subtitle"]}</p></div>', lang)
html(f'<div class="disclaimer">⚠️ {t["disclaimer"]}</div>', lang)

if not os.path.exists(cfg["checkpoint"]):
    st.error(t["no_model"].format(cfg["checkpoint"]))
    st.stop()

# ----------------------------------------------------------------- input
def _on_upload():
    st.session_state.source = "upload" if st.session_state.get("uploader") is not None else None


def _pick(key):
    st.session_state.source = f"sample:{key}"


uploaded = st.file_uploader(t["upload"], type=["png", "jpg", "jpeg"], key="uploader", on_change=_on_upload)
html(f'<p class="muted">{t["or_sample"]}</p>', lang)
cols = st.columns(4)
for col, (key, (_, cls)) in zip(cols, SAMPLES.items()):
    col.button(info_txt[cls]["name"], key=f"btn_{key}", on_click=_pick, args=(key,), width="stretch",
               icon=":material/radiology:")

source = st.session_state.get("source")
image_bytes, true_cls = None, None
if source == "upload" and uploaded is not None:
    image_bytes = uploaded.getvalue()
elif source and source.startswith("sample:"):
    path, true_cls = SAMPLES[source.split(":", 1)[1]]
    with open(path, "rb") as fh:
        image_bytes = fh.read()

if image_bytes is None:
    st.info(t["start"])
    st.stop()

with st.spinner(t["analyzing"]):
    load_models(cfg["checkpoint"])
    gray, probs, colored, info = run_analysis(image_bytes)

classes = load_models(cfg["checkpoint"])[2]["classes"]
pred = info["prediction"]
conf = float(probs[classes.index(pred)])
is_normal = pred == cfg.get("normal_class", "Normal")

# ----------------------------------------------------------------- result card
accent = "#15803D" if is_normal else "#C2410C"
level = "high" if conf >= 0.90 else "mid" if conf >= 0.70 else "low"
badge_style = {"high": "background:#DCFCE7;color:#166534", "mid": "background:#FEF3C7;color:#92400E",
               "low": "background:#FEE2E2;color:#991B1B"}[level]
true_note = f'<div class="muted" style="margin-top:.5rem">{t["source_sample"].format(info_txt[true_cls]["name"])}</div>' \
    if true_cls else ""
html(f"""<div class="card result" style="--accent:{accent}">
  <div class="label">{t["prediction"]}</div>
  <div class="name">{info_txt[pred]["name"]}</div>
  <div class="prob">{t["probability"]}: {conf:.1%}</div>
  <span class="badge" style="{badge_style}">{t["conf"][level]}</span>
  <div class="muted" style="margin-top:.5rem">{t["any_disease"]}: <b>{info["disease_prob"]:.1%}</b></div>
  {true_note}
</div>""", lang)
if info.get("warning"):
    st.warning(t["mask_warn"].format(info["lung_coverage"]), icon="⚠️")

# ----------------------------------------------------------------- images + legend
c1, c2 = st.columns(2)
with c1:
    html(f'<div class="img-cap">{t["original"]}</div>', lang)
    st.image(gray, width="stretch", clamp=True)
with c2:
    html(f'<div class="img-cap">{t["colored"]}</div>', lang)
    st.image(colored, width="stretch")
fr = info["fractions"]
legend = "".join(f'<div><span class="sw" style="background:rgb{c}"></span>{name} — {fr[k]:.0%}</div>'
                 for (name, c), k in zip(t["legend"], ["red", "yellow", "green"]))
html(f'<div class="muted">{t["area"]}:</div><div class="legend">{legend}</div>', lang)

# ----------------------------------------------------------------- probability bars
bars = ""
for i in np.argsort(-probs):
    c, p = classes[i], float(probs[i])
    color = "#0E7490" if c == pred else "#94A3B8"
    bars += (f'<div class="bar-row"><div class="bar-head"><span>{info_txt[c]["name"]}</span><b>{p:.1%}</b></div>'
             f'<div class="bar-bg"><div class="bar-fill" style="width:{p * 100:.1f}%;background:{color}"></div></div></div>')
html(f'<div class="card"><h4 style="margin-top:0">{t["all_probs"]}</h4>{bars}</div>', lang)

# ----------------------------------------------------------------- disease explanation


def info_block(cls):
    d = info_txt[cls]
    items = "".join(f"<li>{escape(s)}</li>" for s in d["symptoms"])
    return (f'<h4>{t["what"]}</h4><p>{md_bold(d["what"])}</p>'
            f'<h4>{t["xray"]}</h4><p>{md_bold(d["xray"])}</p>'
            f'<h4>{t["symptoms"]}</h4><ul>{items}</ul>'
            f'<h4>{t["doctor"]}</h4><p>{md_bold(d["doctor"])}</p>')


html(f'<div class="card"><h3 style="margin-top:0">{t["about_result"].format(info_txt[pred]["name"])}</h3>'
     f'{info_block(pred)}</div>', lang, "info")

with st.expander(t["other"]):
    others = [c for c in CLASS_ORDER if c != pred]
    for tab, c in zip(st.tabs([info_txt[c]["name"] for c in others]), others):
        with tab:
            html(info_block(c), lang, "info")

with st.expander(t["sources"]):
    used = []
    for c in CLASS_ORDER:
        used += [s for s in info_txt[c]["sources"] if s not in used]
    links = "".join(f'<li><a href="{SOURCES[s][1]}" target="_blank">{SOURCES[s][0]}</a></li>' for s in used)
    html(f'<ul>{links}</ul><p class="muted">{t["sources_note"]}</p>', lang, "info")

html(f'<div class="disclaimer" style="margin-top:1rem">⚠️ {t["disclaimer"]}</div>', lang)
