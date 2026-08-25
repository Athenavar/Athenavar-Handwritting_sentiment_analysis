import os
import sys
import io
import json
import base64
import cv2
import numpy as np
import re
import traceback
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from groq import Groq

# ── Configuration ────────────────────────────────────────────
sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'
os.makedirs(r'D:\kannada_app', exist_ok=True)
os.chdir(r'D:\kannada_app')

GROQ_API_KEY = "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"

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['JSON_AS_ASCII'] = False

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'}
client = Groq(api_key=GROQ_API_KEY)

CLEANED_DIR = r'D:\kannada_cleaned'
IMG_PATH = os.path.join(CLEANED_DIR, 'images')
LBL_PATH = os.path.join(CLEANED_DIR, 'labels')

# ── Upload history for comparison plots ──────────────────────
UPLOAD_HISTORY = []

# ── Sentiment Word Lists ──────────────────────────────────────
POSITIVE_WORDS = [
    'ಸಂತೋಷ','ಸಂತೋಷವಾಗಿ','ಪ್ರೀತಿ','ಒಳ್ಳೆಯ','ಸುಂದರ','ಆನಂದ',
    'ಶ್ರೇಷ್ಠ','ಉತ್ತಮ','ಯಶಸ್ಸು','ಧೈರ್ಯ','ಸ್ನೇಹ','ನಗು','ಇಷ್ಟ',
    'ಇಷ್ಟಪಡುತ್ತೇನೆ','ಚೆನ್ನಾಗಿದೆ','ಪ್ರೀತಿಸುತ್ತೇನೆ','ಸಂತೋಷವಾಗಿದ್ದೇನೆ',
    'happy','joy','love','good','great','excellent','success',
    'wonderful','beautiful','amazing','positive','smile','peace',
    'like','enjoy','pleased','glad','cheerful'
]
NEGATIVE_WORDS = [
    'ದುಃಖ','ಅಳು','ಕೋಪ','ಭಯ','ನೋವು','ಕಷ್ಟ','ಚಿಂತೆ',
    'ಹತಾಶ','ಸೋಲು','ಕೆಟ್ಟ','ನಿರಾಶೆ','ಅಪಾಯ','ಬೇಜಾರು',
    'sad','cry','anger','fear','pain','bad','hate',
    'terrible','horrible','negative','failure','stress','worry',
    'dislike','unhappy','depressed','anxious'
]

# ── Plot helpers ──────────────────────────────────────────────
PLOT_KEYS   = ["angle","pressure","size","density","slant","g_score"]
PLOT_LABELS = {
    "angle":    "Baseline\nAngle",
    "pressure": "Stroke\nPressure",
    "size":     "Letter\nSize",
    "density":  "Stroke\nDensity",
    "slant":    "Slant\nAngle",
    "g_score":  "Graphology\nScore",
}
PLOT_COLORS = ["#3b6fd4","#e07b39","#4caf50","#9c27b0","#f44336","#00bcd4"]
PLOT_RANGES = {
    "angle":    (-30,  30),
    "pressure": (100, 255),
    "size":     (0,    60),
    "density":  (0,   0.5),
    "slant":    (-90,  90),
    "g_score":  (-3,    3),
}

def _norm(value, key):
    lo, hi = PLOT_RANGES[key]
    return float(np.clip((value - lo) / (hi - lo) * 100, 0, 100))

def _fig_to_b64(fig):
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def _radar(filename, features):
    n      = len(PLOT_KEYS)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    vals   = [_norm(features[k], k) for k in PLOT_KEYS] 
    vals  += vals[:1]

    fig, ax = plt.subplots(figsize=(4.5,4.5),
                           subplot_kw=dict(polar=True), facecolor='#f9f9f6')
    ax.set_facecolor('#f9f9f6')
    ax.plot(angles, vals, 'o-', color='#3b6fd4', linewidth=2.2, markersize=5)
    ax.fill(angles, vals, alpha=0.2, color='#3b6fd4')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([PLOT_LABELS[k] for k in PLOT_KEYS], fontsize=7.5, color='#444')
    ax.set_ylim(0,100)
    ax.yaxis.set_tick_params(labelsize=6, labelcolor='#aaa')
    ax.grid(color='#ddd', linestyle='--', linewidth=0.6)
    ax.spines['polar'].set_color('#ddd')
    for angle, val, key in zip(angles[:-1], vals[:-1], PLOT_KEYS):
        ax.text(angle, val+9, f'{features[key]:.1f}',
                ha='center', va='center', fontsize=6.5,
                color='#3b6fd4', fontweight='bold')
    ax.set_title(f'Feature Radar — {filename[:18]}',
                 fontsize=9, fontweight='bold', pad=16, color='#222')
    return _fig_to_b64(fig)

def _bar(filename, features):
    vals  = [_norm(features[k], k) for k in PLOT_KEYS]
    names = [PLOT_LABELS[k].replace('\n',' ') for k in PLOT_KEYS]
    fig, ax = plt.subplots(figsize=(6,3.8), facecolor='#f9f9f6')
    ax.set_facecolor('#fafaf8')
    bars = ax.barh(names, vals, color=PLOT_COLORS,
                   height=0.55, edgecolor='white', linewidth=0.8)
    for bar, val, key in zip(bars, vals, PLOT_KEYS):
        ax.text(val+1, bar.get_y()+bar.get_height()/2,
                f'{features[key]:.2f}',
                va='center', fontsize=7.5, color='#444')
    ax.set_xlim(0,115)
    ax.set_xlabel('Normalized Score (0–100)', fontsize=8, color='#666')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='both', labelsize=8, colors='#555')
    ax.set_title(f'Feature Values — {filename[:18]}',
                 fontsize=9, fontweight='bold', color='#222')
    plt.tight_layout()
    return _fig_to_b64(fig)

def _gauge(filename, features):
    g_score    = features.get("g_score", 0)
    norm_score = _norm(g_score, "g_score")
    angle_deg  = 180 - (norm_score/100*180)
    needle_rad = np.radians(angle_deg)

    fig, ax = plt.subplots(figsize=(5,3.2), facecolor='#f9f9f6')
    ax.set_facecolor('#f9f9f6')
    ax.set_aspect('equal')
    ax.axis('off')

    for start, end, color in [(0,60,'#ffcdd2'),(60,120,'#fff9c4'),(120,180,'#c8e6c9')]:
        theta = np.linspace(np.radians(180-end), np.radians(180-start), 80)
        xs = np.concatenate([np.cos(theta), 0.55*np.cos(theta[::-1])])
        ys = np.concatenate([np.sin(theta), 0.55*np.sin(theta[::-1])])
        ax.fill(xs, ys, color=color, alpha=0.9)

    for tick_val, label in zip([0,33,66,100],['Neg','Low','Good','High']):
        t = np.radians(180 - tick_val/100*180)
        ax.plot([0.52*np.cos(t),0.58*np.cos(t)],
                [0.52*np.sin(t),0.58*np.sin(t)], color='#666', linewidth=1.2)
        ax.text(0.7*np.cos(t), 0.7*np.sin(t), label,
                ha='center', va='center', fontsize=7, color='#555')

    ax.annotate('',
        xy=(0.88*np.cos(needle_rad), 0.88*np.sin(needle_rad)),
        xytext=(0,0),
        arrowprops=dict(arrowstyle='->', color='#333', lw=2.8, mutation_scale=14))
    ax.plot(0,0,'o', color='#333', markersize=10, zorder=5)

    sc_color = '#c62828' if norm_score<33 else '#f57f17' if norm_score<66 else '#2e7d32'
    ax.text(0,-0.3, f'{g_score:+.2f}',
            ha='center', va='center', fontsize=18, fontweight='bold', color=sc_color)
    ax.text(0,-0.48,'Graphology Score',
            ha='center', va='center', fontsize=8, color='#777')
    ax.set_xlim(-1.2,1.2)
    ax.set_ylim(-0.65,1.1)
    ax.set_title(f'Score Gauge — {filename[:18]}',
                 fontsize=9, fontweight='bold', color='#222', pad=4)
    plt.tight_layout()
    return _fig_to_b64(fig)

def _history():
    fig, ax = plt.subplots(figsize=(7,4), facecolor='#f9f9f6')
    ax.set_facecolor('#fafaf8')
    if len(UPLOAD_HISTORY) < 2:
        ax.text(0.5,0.5,'Upload at least 2 images\nto see progress',
                ha='center', va='center', fontsize=11, color='#aaa',
                transform=ax.transAxes)
        ax.axis('off')
        ax.set_title('Progress Over Uploads', fontsize=9, fontweight='bold', color='#222')
        plt.tight_layout()
        return _fig_to_b64(fig)

    uploads = [f"#{i+1}\n{h['name'][:8]}" for i,h in enumerate(UPLOAD_HISTORY)]
    for key, color in zip(
        ["angle","pressure","size","density"],
        ['#3b6fd4','#e07b39','#4caf50','#9c27b0']
    ):
        vals  = [_norm(h[key], key) for h in UPLOAD_HISTORY]
        label = PLOT_LABELS[key].replace('\n',' ')
        ax.plot(uploads, vals, 'o-', label=label, color=color,
                linewidth=2, markersize=6)
        ax.annotate(f'{vals[-1]:.0f}',
                    xy=(len(uploads)-1, vals[-1]),
                    xytext=(4,4), textcoords='offset points',
                    fontsize=7, color=color)

    ax.set_ylim(0,110)
    ax.set_ylabel('Normalized Score', fontsize=8, color='#666')
    ax.legend(fontsize=7.5, loc='upper left', framealpha=0.8, edgecolor='#ddd')
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='both', labelsize=7.5, colors='#555')
    ax.set_title('Graphology Progress Over Uploads',
                 fontsize=9, fontweight='bold', color='#222')
    plt.tight_layout()
    return _fig_to_b64(fig)

def _comparison():
    n      = len(PLOT_KEYS)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(4.5,4.5),
                           subplot_kw=dict(polar=True), facecolor='#f9f9f6')
    ax.set_facecolor('#f9f9f6')

    if not UPLOAD_HISTORY:
        ax.text(0,0,'No uploads yet',
                ha='center', va='center', fontsize=10, color='#aaa')
        ax.set_title('Comparison', fontsize=9, fontweight='bold', color='#222')
        return _fig_to_b64(fig)

    recent = UPLOAD_HISTORY[-3:]
    clrs   = ['#3b6fd4','#e07b39','#4caf50']
    for idx, entry in enumerate(recent):
        vals = [_norm(entry[k], k) for k in PLOT_KEYS]
        vals += vals[:1]
        label = f"#{len(UPLOAD_HISTORY)-len(recent)+idx+1} {entry['name'][:10]}"
        ax.plot(angles, vals, 'o-', color=clrs[idx],
                linewidth=2, markersize=5, label=label)
        ax.fill(angles, vals, alpha=0.1, color=clrs[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([PLOT_LABELS[k] for k in PLOT_KEYS], fontsize=7.5, color='#444')
    ax.set_ylim(0,100)
    ax.yaxis.set_tick_params(labelsize=6, labelcolor='#aaa')
    ax.grid(color='#ddd', linestyle='--', linewidth=0.6)
    ax.spines['polar'].set_color('#ddd')
    if len(recent) > 1:
        ax.legend(loc='upper right', bbox_to_anchor=(1.35,1.15),
                  fontsize=7, framealpha=0.9)
    ax.set_title('Comparison — Last 3 Uploads',
                 fontsize=9, fontweight='bold', color='#222', pad=16)
    return _fig_to_b64(fig)

def _heatmap():
    fig, ax = plt.subplots(
        figsize=(8, max(3, len(UPLOAD_HISTORY)*0.5+1.5)),
        facecolor='#f9f9f6'
    )
    ax.set_facecolor('#f9f9f6')

    if not UPLOAD_HISTORY:
        ax.text(0.5,0.5,'No uploads yet',
                ha='center', va='center', fontsize=11, color='#aaa',
                transform=ax.transAxes)
        ax.axis('off')
        ax.set_title('Feature Heatmap', fontsize=9, fontweight='bold', color='#222')
        plt.tight_layout()
        return _fig_to_b64(fig)

    rows     = [f"#{i+1} {h['name'][:12]}" for i,h in enumerate(UPLOAD_HISTORY)]
    feat_lab = [PLOT_LABELS[k].replace('\n',' ') for k in PLOT_KEYS]
    matrix   = np.array([
        [_norm(h[k], k) for k in PLOT_KEYS]
        for h in UPLOAD_HISTORY
    ])

    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto',
                   vmin=0, vmax=100, interpolation='nearest')
    ax.set_xticks(range(len(PLOT_KEYS)))
    ax.set_xticklabels(feat_lab, fontsize=8, rotation=25, ha='right', color='#444')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8, color='#444')

    for i in range(len(UPLOAD_HISTORY)):
        for j,key in enumerate(PLOT_KEYS):
            ax.text(j, i, f'{UPLOAD_HISTORY[i][key]:.1f}',
                    ha='center', va='center', fontsize=7,
                    color='#222', fontweight='500')

    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02,
                 label='Normalized Score (0–100)')
    ax.set_title('Feature Heatmap — All Uploads',
                 fontsize=9, fontweight='bold', color='#222', pad=10)
    plt.tight_layout()
    return _fig_to_b64(fig)

def generate_all_plots(filename, features):
    """Generate all 6 plots and return as base64 dict."""
    UPLOAD_HISTORY.append({
        "name":     filename,
        "angle":    features.get("angle",    0),
        "pressure": features.get("pressure", 0),
        "size":     features.get("size",     0),
        "density":  features.get("density",  0),
        "slant":    features.get("slant",    0),
        "g_score":  features.get("g_score",  0),
    })
    return {
        "radar":      _radar(filename, features),
        "bar":        _bar(filename, features),
        "gauge":      _gauge(filename, features),
        "history":    _history(),
        "comparison": _comparison(),
        "heatmap":    _heatmap(),
    }

# ── Graphology Analyzer ──────────────────────────────────────
class HandwritingAnalyzer:
    def __init__(self, image_path):
        self.image_path = image_path
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not read image: {image_path}")
        self.gray   = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.thresh = None

    def preprocess(self):
        denoised    = cv2.fastNlMeansDenoising(self.gray, h=10)
        self.thresh = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 21, 10
        )
        kernel      = np.ones((2,2), np.uint8)
        self.thresh = cv2.morphologyEx(self.thresh, cv2.MORPH_OPEN, kernel)

    def get_baseline_angle(self):
        coords = np.column_stack(np.where(self.thresh > 0))
        if len(coords) < 5: return 0.0
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90+angle) if angle < -45 else -angle
        return round(float(angle), 2)

    def get_pressure(self):
        px = self.thresh[self.thresh > 0]
        return round(float(np.mean(px)), 2) if len(px) > 0 else 0.0

    def get_letter_size(self):
        contours, _ = cv2.findContours(
            self.thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        heights = [cv2.boundingRect(c)[3] for c in contours
                   if cv2.contourArea(c) > 10]
        return round(float(np.mean(heights)), 2) if heights else 0.0

    def get_stroke_density(self):
        return round(np.count_nonzero(self.thresh)/self.thresh.size, 4)

    def get_slant(self):
        coords = np.column_stack(np.where(self.thresh > 0))
        if len(coords) < 5: return 0.0
        line = cv2.fitLine(coords, cv2.DIST_L2, 0, 0.01, 0.01)
        vx   = float(line[0].flat[0])
        vy   = float(line[1].flat[0])
        return round(float(np.degrees(np.arctan2(vy, vx))), 2)

    def graphology_sentiment(self, angle, pressure, size, density):
        score  = 0
        traits = []
        if angle > 2.0:
            score += 1;   traits.append("Rising Baseline → Optimistic")
        elif angle < -2.0:
            score -= 1;   traits.append("Falling Baseline → Pessimistic")
        if pressure > 200:
            score -= 0.5; traits.append("Heavy Pressure → Stressed")
        elif pressure < 150:
            score += 0.5; traits.append("Light Pressure → Calm")
        if size > 30:
            score += 0.5; traits.append("Large Letters → Confident")
        elif size < 10:
            score -= 0.5; traits.append("Small Letters → Anxious")
        if density > 0.3:
            score -= 0.5; traits.append("High Density → Tense")
        elif density < 0.1:
            score += 0.5; traits.append("Low Density → Relaxed")
        return round(score, 2), traits

    def analyze(self):
        self.preprocess()
        angle    = self.get_baseline_angle()
        pressure = self.get_pressure()
        size     = self.get_letter_size()
        density  = self.get_stroke_density()
        slant    = self.get_slant()
        g_score, g_traits = self.graphology_sentiment(angle, pressure, size, density)
        return {
            'angle': angle, 'pressure': pressure,
            'size':  size,  'density':  density,
            'slant': slant, 'g_score':  g_score,
            'g_traits': g_traits
        }

# ── Helpers ───────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

def get_mime_type(filename):
    ext = filename.rsplit('.',1)[1].lower()
    return {'jpg':'image/jpeg','jpeg':'image/jpeg','png':'image/png',
            'gif':'image/gif','webp':'image/webp','bmp':'image/bmp'
            }.get(ext,'image/jpeg')

def img_to_b64(path):
    with open(path,'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def thresh_to_b64(thresh):
    _, buf = cv2.imencode('.jpg', thresh)
    return base64.b64encode(buf).decode('utf-8')

def text_sentiment(kannada_text, english_text):
    score    = 0
    traits   = []
    combined = (kannada_text+' '+english_text).lower()
    for w in POSITIVE_WORDS:
        if w.lower() in combined:
            score += 1; traits.append(f'Positive word: "{w}"')
    for w in NEGATIVE_WORDS:
        if w.lower() in combined:
            score -= 1; traits.append(f'Negative word: "{w}"')
    return round(score,2), traits

# ── Groq OCR ──────────────────────────────────────────────────
def translate_with_groq(image_data: bytes, mime_type: str) -> dict:
    image_b64 = base64.b64encode(image_data).decode('utf-8')
    response  = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{
            "role": "user",
            "content": [
                {"type":"image_url",
                 "image_url":{"url":f"data:{mime_type};base64,{image_b64}"}},
                {"type":"text","text":"""You are an expert in Kannada language, including handwritten and printed Kannada script.

Analyze this image and:
1. Extract ALL Kannada text visible in the image
2. Provide an accurate English translation
3. Note any nuances or cultural context if relevant

Respond in this exact JSON format with no extra text:
{
  "extracted_kannada": "the exact Kannada text from the image",
  "english_translation": "the accurate English translation",
  "confidence": "high/medium/low",
  "notes": "any relevant notes or empty string"
}"""}
            ]
        }],
        max_tokens=1024
    )
    text = response.choices[0].message.content.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"): text = text[4:]
    return json.loads(text.strip())

# ── Core Pipeline ─────────────────────────────────────────────
def analyze_image(img_path, use_groq=True, image_data=None,
                  mime_type=None, filename="upload"):
    print(f"[DEBUG] Analyzing: {img_path}")

    # 1. Graphology
    analyzer = HandwritingAnalyzer(img_path)
    features = analyzer.analyze()
    print(f"[DEBUG] Graphology: {features}")

    # 2. OCR
    if use_groq and image_data:
        groq_result  = translate_with_groq(image_data, mime_type)
        kannada_text = groq_result.get('extracted_kannada','')
        english_text = groq_result.get('english_translation','')
        confidence   = groq_result.get('confidence','medium')
        notes        = groq_result.get('notes','')
        ocr_source   = 'Groq Vision'
    else:
        kannada_text = 'Unknown'
        english_text = 'N/A'
        confidence   = 'low'
        notes        = ''
        ocr_source   = 'Dataset Label'

    print(f"[DEBUG] Text: {kannada_text} -> {english_text}")

    # 3. Text sentiment
    t_score, t_traits = text_sentiment(kannada_text, english_text)

    # 4. Combined score
    combined_score = round((features['g_score']*0.6)+(t_score*0.4),2)
    if combined_score >= 0.5:   sentiment = 'POSITIVE'
    elif combined_score <= -0.5: sentiment = 'NEGATIVE'
    else:                        sentiment = 'NEUTRAL'

    # 5. Generate plots
    plots = generate_all_plots(filename, features)

    return {
        'kannada_text':   kannada_text,
        'english_text':   english_text,
        'confidence':     confidence,
        'notes':          notes,
        'ocr_source':     ocr_source,
        'angle':          features['angle'],
        'pressure':       features['pressure'],
        'size':           features['size'],
        'density':        features['density'],
        'slant':          features['slant'],
        'g_score':        features['g_score'],
        't_score':        t_score,
        'combined_score': combined_score,
        'sentiment':      sentiment,
        'g_traits':       features['g_traits'],
        't_traits':       t_traits,
        'original_image': img_to_b64(img_path),
        'processed_image':thresh_to_b64(analyzer.thresh),
        'plots':          plots,
    }

# ── HTML ──────────────────────────────────────────────────────
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Kannada Handwriting Sentiment Analyzer</title>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Serif+Kannada:wght@400;600&family=Playfair+Display:ital,wght@0,700;1,400&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --ink:#1a1208; --paper:#faf7f2; --parchment:#f0ebe0;
      --saffron:#e8892a; --deep-red:#8b2635; --gold:#c9933a;
      --muted:#7a6e5f; --border:#d4c9b5; --success:#2d6a4f;
      --positive:#2d6a4f; --neutral:#c9933a; --negative:#8b2635;
    }
    body { font-family:'DM Sans',sans-serif; background:var(--paper); color:var(--ink); min-height:100vh; }
    body::before {
      content:''; position:fixed; inset:0; pointer-events:none; z-index:0;
      background: radial-gradient(ellipse at 20% 10%,rgba(232,137,42,0.06) 0%,transparent 50%),
                  radial-gradient(ellipse at 80% 90%,rgba(139,38,53,0.05) 0%,transparent 50%);
    }
    .page { position:relative; z-index:1; max-width:1000px; margin:0 auto; padding:2rem 1.5rem 4rem; }
    header { text-align:center; padding:2rem 0; }
    .script-accent { font-family:'Noto Serif Kannada',serif; font-size:1.8rem; color:var(--saffron); display:block; margin-bottom:0.5rem; opacity:0.85; }
    h1 { font-family:'Playfair Display',serif; font-size:clamp(2rem,4vw,2.8rem); font-weight:700; }
    h1 em { font-style:italic; color:var(--saffron); }
    .subtitle { margin-top:0.75rem; font-size:1rem; color:var(--muted); font-weight:300; }
    .divider { width:60px; height:2px; background:linear-gradient(90deg,transparent,var(--gold),transparent); margin:1.5rem auto; }

    .tabs { display:flex; gap:1rem; justify-content:center; margin-bottom:2rem; }
    .tab { padding:0.8rem 1.5rem; background:var(--parchment); border:1.5px solid var(--border); border-radius:8px; cursor:pointer; font-weight:500; color:var(--muted); transition:all 0.2s; }
    .tab.active { background:var(--ink); color:var(--paper); border-color:var(--ink); }
    .tab-content { display:none; }
    .tab-content.active { display:block; animation:fadeUp 0.3s ease; }

    .drop-zone { border:1.5px dashed var(--border); border-radius:16px; background:var(--parchment); padding:3rem 2rem; text-align:center; cursor:pointer; transition:all 0.25s ease; position:relative; overflow:hidden; }
    .drop-zone::before { content:''; position:absolute; inset:0; opacity:0; transition:opacity 0.3s; background:radial-gradient(ellipse at center,rgba(232,137,42,0.04) 0%,transparent 70%); }
    .drop-zone:hover,.drop-zone.drag-over { border-color:var(--saffron); background:#f5ede0; }
    .drop-zone:hover::before,.drop-zone.drag-over::before { opacity:1; }
    .drop-icon { width:56px; height:56px; margin:0 auto 1rem; background:var(--paper); border-radius:50%; display:flex; align-items:center; justify-content:center; border:1.5px solid var(--border); font-size:1.5rem; transition:transform 0.2s,border-color 0.2s; }
    .drop-zone:hover .drop-icon { transform:scale(1.08); border-color:var(--saffron); }
    .drop-text { font-size:0.95rem; color:var(--muted); line-height:1.6; }
    .drop-text strong { color:var(--saffron); font-weight:500; cursor:pointer; }
    .drop-formats { font-size:0.78rem; color:var(--border); margin-top:0.4rem; letter-spacing:0.05em; text-transform:uppercase; }
    #fileInput { display:none; }

    .filename-row { display:flex; gap:12px; max-width:500px; margin:0 auto; }
    input[type="text"] { flex:1; padding:14px 18px; background:var(--paper); border:1.5px solid var(--border); border-radius:10px; color:var(--ink); font-size:1rem; outline:none; transition:border 0.3s; font-family:'DM Mono',monospace; }
    input[type="text"]:focus { border-color:var(--saffron); }

    .preview-wrap { display:none; margin-top:1rem; border:1px solid var(--border); border-radius:12px; overflow:hidden; background:var(--parchment); }
    .preview-wrap.visible { display:block; animation:fadeUp 0.3s ease; }
    .preview-header { display:flex; align-items:center; justify-content:space-between; padding:0.6rem 1rem; background:var(--paper); border-bottom:1px solid var(--border); font-size:0.82rem; color:var(--muted); }
    .preview-filename { font-family:'DM Mono',monospace; font-size:0.78rem; }
    .btn-clear { background:none; border:none; color:var(--muted); cursor:pointer; font-size:0.82rem; padding:2px 8px; border-radius:4px; transition:color 0.2s; }
    .btn-clear:hover { color:var(--deep-red); }
    #previewImg { width:100%; max-height:360px; object-fit:contain; display:block; padding:1rem; }

    .btn-analyze { width:100%; padding:0.9rem; background:var(--ink); color:var(--paper); border:none; border-radius:10px; font-family:'DM Sans',sans-serif; font-size:1rem; font-weight:500; cursor:pointer; letter-spacing:0.03em; transition:all 0.2s; display:flex; align-items:center; justify-content:center; gap:0.5rem; margin-top:1rem; }
    .btn-analyze:hover:not(:disabled) { background:#2e2416; transform:translateY(-1px); }
    .btn-analyze:disabled { opacity:0.5; cursor:not-allowed; }
    .spinner { width:16px; height:16px; border:2px solid rgba(250,247,242,0.3); border-top-color:var(--paper); border-radius:50%; animation:spin 0.7s linear infinite; display:none; }
    .btn-analyze.loading .spinner { display:block; }
    .btn-analyze.loading .btn-label { opacity:0.7; }

    .results { display:none; margin-top:2rem; }
    .results.visible { display:block; animation:fadeUp 0.4s ease; }

    .sentiment-banner { border-radius:14px; padding:1.5rem; text-align:center; margin-bottom:1.5rem; border:2px solid; font-family:'Playfair Display',serif; }
    .sentiment-banner.positive { background:rgba(45,106,79,0.08); border-color:var(--positive); color:var(--positive); }
    .sentiment-banner.neutral  { background:rgba(201,147,58,0.08); border-color:var(--neutral);  color:var(--neutral); }
    .sentiment-banner.negative { background:rgba(139,38,53,0.08);  border-color:var(--negative); color:var(--negative); }
    .sentiment-emoji { font-size:2.5rem; margin-bottom:0.5rem; }
    .sentiment-label { font-size:1.5rem; font-weight:700; }
    .sentiment-score { font-size:0.9rem; opacity:0.8; margin-top:0.3rem; font-family:'DM Sans',sans-serif; }

    .results-grid { display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-bottom:1rem; }
    @media(max-width:700px){.results-grid{grid-template-columns:1fr}}
    .result-card { background:var(--paper); border:1px solid var(--border); border-radius:14px; overflow:hidden; }
    .card-head { padding:0.7rem 1.2rem; background:var(--parchment); border-bottom:1px solid var(--border); display:flex; align-items:center; gap:0.5rem; }
    .card-label { font-size:0.72rem; font-weight:500; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); }
    .card-body { padding:1.2rem; min-height:80px; }
    .kannada-text { font-family:'Noto Serif Kannada',serif; font-size:1.3rem; line-height:1.8; color:var(--ink); }
    .english-text { font-family:'Playfair Display',serif; font-size:1.1rem; line-height:1.7; font-style:italic; color:var(--muted); }

    .image-compare { display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-bottom:1rem; }
    .image-box { background:var(--paper); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
    .image-box h4 { padding:0.6rem 1rem; background:var(--parchment); border-bottom:1px solid var(--border); font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }
    .image-box img { width:100%; max-height:200px; object-fit:contain; display:block; padding:1rem; }

    .metrics-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:0.8rem; margin-bottom:1rem; }
    @media(max-width:600px){.metrics-grid{grid-template-columns:repeat(2,1fr)}}
    .metric-card { background:var(--paper); border:1px solid var(--border); border-radius:10px; padding:1rem; text-align:center; }
    .metric-card .label { font-size:0.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }
    .metric-card .value { font-size:1.4rem; font-weight:600; color:var(--ink); margin:0.3rem 0; font-family:'DM Mono',monospace; }
    .metric-card .desc  { font-size:0.75rem; color:var(--border); }

    .traits-box { background:var(--parchment); border:1px solid var(--border); border-radius:12px; padding:1.2rem; margin-bottom:1rem; }
    .traits-box h3 { font-size:0.8rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.8rem; }
    .trait-tag { display:inline-block; padding:5px 12px; margin:3px; border-radius:20px; font-size:0.82rem; background:var(--paper); border:1px solid var(--border); color:var(--ink); }
    .trait-tag.graphology { border-color:var(--saffron); }
    .trait-tag.text       { border-color:var(--deep-red); }
    .no-traits { color:var(--muted); font-style:italic; font-size:0.9rem; }

    .confidence-row { display:flex; align-items:center; justify-content:space-between; padding:0.75rem 1.2rem; background:var(--parchment); border-radius:10px; margin-bottom:1rem; font-size:0.85rem; }
    .confidence-label { color:var(--muted); }
    .confidence-badge { padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:500; letter-spacing:0.04em; text-transform:uppercase; }
    .conf-high   { background:rgba(45,106,79,0.1);   color:var(--success); }
    .conf-medium { background:rgba(201,147,58,0.12); color:var(--gold); }
    .conf-low    { background:rgba(139,38,53,0.1);   color:var(--deep-red); }

    .notes-card { background:rgba(232,137,42,0.05); border:1px solid rgba(232,137,42,0.2); border-radius:10px; padding:1rem 1.2rem; font-size:0.88rem; color:var(--muted); line-height:1.6; display:none; margin-bottom:1rem; }
    .notes-card.visible { display:block; }
    .notes-card strong { color:var(--saffron); font-weight:500; }

    /* plots section */
    .plots-section { margin-top:1.5rem; }
    .plots-header { display:flex; align-items:center; justify-content:space-between; padding:0.7rem 1.2rem; background:var(--parchment); border:1px solid var(--border); border-radius:10px 10px 0 0; cursor:pointer; }
    .plots-header span { font-size:0.78rem; font-weight:600; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); }
    .plots-arrow { transition:transform 0.25s; font-size:0.75rem; color:var(--muted); }
    .plots-header.open .plots-arrow { transform:rotate(180deg); }
    .plots-body { display:none; border:1px solid var(--border); border-top:none; border-radius:0 0 10px 10px; padding:1rem; background:var(--paper); }
    .plots-body.open { display:block; animation:fadeUp 0.3s ease; }
    .plots-grid { display:grid; grid-template-columns:1fr 1fr; gap:1rem; }
    @media(max-width:650px){.plots-grid{grid-template-columns:1fr}}
    .plot-card { background:var(--parchment); border:1px solid var(--border); border-radius:10px; overflow:hidden; }
    .plot-card-head { padding:0.5rem 0.9rem; font-size:0.68rem; font-weight:600; letter-spacing:0.07em; text-transform:uppercase; color:var(--muted); border-bottom:1px solid var(--border); background:var(--paper); }
    .plot-card img { width:100%; display:block; }

    .error-box { display:none; background:rgba(139,38,53,0.06); border:1px solid rgba(139,38,53,0.2); border-radius:10px; padding:1rem 1.2rem; color:var(--deep-red); font-size:0.9rem; margin-top:1rem; }
    .error-box.visible { display:block; animation:fadeUp 0.3s ease; }

    footer { text-align:center; margin-top:3rem; font-size:0.78rem; color:var(--border); }
    @keyframes spin    { to { transform:rotate(360deg); } }
    @keyframes fadeUp  { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }
  </style>
</head>
<body>
<div class="page">
  <header>
    <span class="script-accent">ಕನ್ನಡ ಭಾವನೆ ವಿಶ್ಲೇಷಕ</span>
    <h1>Kannada <em>Sentiment</em> Analyzer</h1>
    <p class="subtitle">Handwriting analysis + AI translation + Emotional sentiment detection</p>
    <div class="divider"></div>
  </header>

  <div class="tabs">
    <div class="tab active" onclick="switchTab('upload')">📁 Upload Image</div>
    <div class="tab" onclick="switchTab('filename')">🔍 Search Dataset</div>
  </div>

  <div class="tab-content active" id="tab-upload">
    <div class="drop-zone" id="dropZone">
      <div class="drop-icon">✍️</div>
      <p class="drop-text">Drag & drop your Kannada handwriting, or <strong onclick="document.getElementById('fileInput').click()">browse files</strong></p>
      <p class="drop-formats">PNG · JPG · WebP · BMP</p>
    </div>
    <input type="file" id="fileInput" accept="image/*">
    <div class="preview-wrap" id="previewWrap">
      <div class="preview-header">
        <span class="preview-filename" id="previewName">—</span>
        <button class="btn-clear" onclick="clearFile()">✕ Remove</button>
      </div>
      <img id="previewImg" src="" alt="Preview">
    </div>
    <button class="btn-analyze" id="analyzeBtn" disabled onclick="doAnalyze('upload')">
      <div class="spinner"></div>
      <span class="btn-label">Analyze Handwriting</span>
    </button>
    <div class="error-box" id="errorBox"></div>
  </div>

  <div class="tab-content" id="tab-filename">
    <div style="text-align:center;padding:2rem;background:var(--parchment);border-radius:16px;border:1.5px dashed var(--border);">
      <p style="color:var(--muted);margin-bottom:1rem;">Enter image filename from dataset (e.g., <code style="background:var(--paper);padding:2px 6px;border-radius:4px;font-family:'DM Mono',monospace;">1000766</code>)</p>
      <div class="filename-row">
        <input type="text" id="filenameInput" placeholder="e.g. 1000766 or 1376646.jpg" onkeydown="if(event.key==='Enter') doAnalyze('filename')">
        <button class="btn-analyze" style="width:auto;margin-top:0;padding:14px 24px;" onclick="doAnalyze('filename')">
          <span class="btn-label">Analyze</span>
        </button>
      </div>
    </div>
    <div class="error-box" id="errorBoxFilename"></div>
  </div>

  <div class="results" id="results">
    <div class="sentiment-banner" id="sentimentBanner">
      <div class="sentiment-emoji" id="sentimentEmoji"></div>
      <div class="sentiment-label"  id="sentimentLabel"></div>
      <div class="sentiment-score"  id="sentimentScore"></div>
    </div>

    <div class="confidence-row">
      <span class="confidence-label">Translation Confidence</span>
      <span class="confidence-badge" id="confidenceBadge">—</span>
    </div>

    <div class="image-compare">
      <div class="image-box"><h4>Original Image</h4><img id="originalImg" src="" alt="Original"></div>
      <div class="image-box"><h4>Processed (Graphology)</h4><img id="processedImg" src="" alt="Processed"></div>
    </div>

    <div class="results-grid">
      <div class="result-card">
        <div class="card-head"><span>🔤</span><span class="card-label">Kannada Text</span></div>
        <div class="card-body"><p class="kannada-text" id="kannadaText">—</p></div>
      </div>
      <div class="result-card">
        <div class="card-head"><span>🌐</span><span class="card-label">English Translation</span></div>
        <div class="card-body"><p class="english-text" id="englishText">—</p></div>
      </div>
    </div>

    <div class="notes-card" id="notesCard"><strong>Cultural Note:</strong> <span id="notesText"></span></div>

    <div class="metrics-grid">
      <div class="metric-card"><div class="label">Graphology Score</div><div class="value" id="gScore">-</div><div class="desc">Handwriting analysis</div></div>
      <div class="metric-card"><div class="label">Text Sentiment</div><div class="value" id="tScore">-</div><div class="desc">Word-based analysis</div></div>
      <div class="metric-card"><div class="label">Combined Score</div><div class="value" id="cScore">-</div><div class="desc">60% + 40% weighted</div></div>
      <div class="metric-card"><div class="label">Baseline Angle</div><div class="value" id="mAngle">-</div><div class="desc">Rising = Optimistic</div></div>
      <div class="metric-card"><div class="label">Stroke Pressure</div><div class="value" id="mPressure">-</div><div class="desc">Intensity level</div></div>
      <div class="metric-card"><div class="label">Letter Size</div><div class="value" id="mSize">-</div><div class="desc">Confidence indicator</div></div>
      <div class="metric-card"><div class="label">Stroke Density</div><div class="value" id="mDensity">-</div><div class="desc">Tension level</div></div>
      <div class="metric-card"><div class="label">Slant Angle</div><div class="value" id="mSlant">-</div><div class="desc">Emotional expressiveness</div></div>
      <div class="metric-card"><div class="label">OCR Source</div><div class="value" id="mSource" style="font-size:0.9rem;">-</div><div class="desc">Recognition engine</div></div>
    </div>

    <div class="traits-box">
      <h3>📝 Graphological Traits (Handwriting Psychology)</h3>
      <div id="gTraitsList"></div>
    </div>
    <div class="traits-box">
      <h3>💭 Text-Based Sentiment Traits</h3>
      <div id="tTraitsList"></div>
    </div>

    <!-- Plots dropdown -->
    <div class="plots-section">
      <div class="plots-header" id="plotsToggle" onclick="togglePlots()">
        <span>📊 Graphology Analysis Plots</span>
        <span class="plots-arrow">▼</span>
      </div>
      <div class="plots-body" id="plotsBody">
        <div class="plots-grid">
          <div class="plot-card"><div class="plot-card-head">🕸 Feature Radar</div><img id="plotRadar" src="" alt="radar"></div>
          <div class="plot-card"><div class="plot-card-head">📊 Feature Bars</div><img id="plotBar" src="" alt="bar"></div>
          <div class="plot-card"><div class="plot-card-head">🎯 Score Gauge</div><img id="plotGauge" src="" alt="gauge"></div>
          <div class="plot-card"><div class="plot-card-head">📈 Progress History</div><img id="plotHistory" src="" alt="history"></div>
          <div class="plot-card"><div class="plot-card-head">🔁 Comparison (Last 3)</div><img id="plotComparison" src="" alt="comparison"></div>
          <div class="plot-card"><div class="plot-card-head">🌡 Feature Heatmap</div><img id="plotHeatmap" src="" alt="heatmap"></div>
        </div>
      </div>
    </div>

  </div>

  <footer>Powered by Groq Vision · Graphology Analysis · Sentiment Detection · Matplotlib Plots</footer>
</div>

<script>
  const dropZone  = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const previewWrap = document.getElementById('previewWrap');
  const previewImg  = document.getElementById('previewImg');
  const previewName = document.getElementById('previewName');
  const analyzeBtn  = document.getElementById('analyzeBtn');
  const results     = document.getElementById('results');
  let selectedFile  = null;

  function switchTab(tab) {
    document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t=>t.classList.remove('active'));
    event.target.classList.add('active');
    document.getElementById('tab-'+tab).classList.add('active');
    hideResults();
  }

  dropZone.addEventListener('dragover',e=>{e.preventDefault();dropZone.classList.add('drag-over')});
  dropZone.addEventListener('dragleave',()=>dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop',e=>{
    e.preventDefault();dropZone.classList.remove('drag-over');
    const f=e.dataTransfer.files[0];
    if(f&&f.type.startsWith('image/'))loadFile(f);
  });
  dropZone.addEventListener('click',()=>fileInput.click());
  fileInput.addEventListener('change',()=>{if(fileInput.files[0])loadFile(fileInput.files[0])});

  function loadFile(file){
    selectedFile=file;
    const r=new FileReader();
    r.onload=e=>{
      previewImg.src=e.target.result;
      previewName.textContent=file.name;
      previewWrap.classList.add('visible');
      analyzeBtn.disabled=false;
      hideResults();
    };
    r.readAsDataURL(file);
  }

  function clearFile(){
    selectedFile=null;fileInput.value='';
    previewWrap.classList.remove('visible');
    analyzeBtn.disabled=true;
    hideResults();
  }

  function hideResults(){
    results.classList.remove('visible');
    document.getElementById('errorBox').classList.remove('visible');
    document.getElementById('errorBoxFilename').classList.remove('visible');
  }

  function togglePlots(){
    const hdr=document.getElementById('plotsToggle');
    const bdy=document.getElementById('plotsBody');
    hdr.classList.toggle('open');
    bdy.classList.toggle('open');
  }

  async function doAnalyze(mode){
    const btn      = mode==='upload' ? analyzeBtn : event.target;
    const errorBox = mode==='upload'
      ? document.getElementById('errorBox')
      : document.getElementById('errorBoxFilename');

    btn.disabled=true;
    btn.classList.add('loading');
    hideResults();

    try{
      let res,data;
      if(mode==='upload'){
        if(!selectedFile) throw new Error('No file selected');
        const fd=new FormData();
        fd.append('image',selectedFile);
        res=await fetch('/analyze',{method:'POST',body:fd});
      } else {
        const filename=document.getElementById('filenameInput').value.trim();
        if(!filename) throw new Error('Enter a filename');
        res=await fetch('/analyze_filename',{
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({filename})
        });
      }
      data=await res.json();
      if(!res.ok||data.error) throw new Error(data.error||'Analysis failed');
      displayResults(data);
    } catch(err){
      errorBox.textContent='⚠ '+err.message;
      errorBox.classList.add('visible');
    } finally{
      btn.disabled=false;
      btn.classList.remove('loading');
    }
  }

  function displayResults(data){
    const emojis={POSITIVE:'😊',NEUTRAL:'😐',NEGATIVE:'😔'};
    const banner=document.getElementById('sentimentBanner');
    banner.className='sentiment-banner '+data.sentiment.toLowerCase();
    document.getElementById('sentimentEmoji').textContent=emojis[data.sentiment];
    document.getElementById('sentimentLabel').textContent=data.sentiment;
    document.getElementById('sentimentScore').textContent=
      `Combined Score: ${data.combined_score} (Graphology: ${data.g_score} × 60% + Text: ${data.t_score} × 40%)`;

    const badge=document.getElementById('confidenceBadge');
    badge.textContent=data.confidence||'unknown';
    badge.className='confidence-badge conf-'+(data.confidence||'low');

    document.getElementById('originalImg').src='data:image/jpeg;base64,'+data.original_image;
    document.getElementById('processedImg').src='data:image/jpeg;base64,'+data.processed_image;
    document.getElementById('kannadaText').textContent=data.kannada_text||'(no text detected)';
    document.getElementById('englishText').textContent=data.english_text||'(no translation)';

    const notesCard=document.getElementById('notesCard');
    if(data.notes){document.getElementById('notesText').textContent=data.notes;notesCard.classList.add('visible');}
    else notesCard.classList.remove('visible');

    document.getElementById('gScore').textContent=data.g_score;
    document.getElementById('tScore').textContent=data.t_score;
    document.getElementById('cScore').textContent=data.combined_score;
    document.getElementById('mAngle').textContent=data.angle+'°';
    document.getElementById('mPressure').textContent=data.pressure;
    document.getElementById('mSize').textContent=data.size;
    document.getElementById('mDensity').textContent=data.density;
    document.getElementById('mSlant').textContent=data.slant+'°';
    document.getElementById('mSource').textContent=data.ocr_source;

    const gDiv=document.getElementById('gTraitsList');
    gDiv.innerHTML=data.g_traits&&data.g_traits.length
      ?data.g_traits.map(t=>`<span class="trait-tag graphology">${t}</span>`).join('')
      :'<span class="no-traits">No significant graphological traits detected</span>';

    const tDiv=document.getElementById('tTraitsList');
    tDiv.innerHTML=data.t_traits&&data.t_traits.length
      ?data.t_traits.map(t=>`<span class="trait-tag text">${t}</span>`).join('')
      :'<span class="no-traits">No sentiment words detected in text</span>';

    // plots
    if(data.plots){
      document.getElementById('plotRadar').src     ='data:image/png;base64,'+data.plots.radar;
      document.getElementById('plotBar').src        ='data:image/png;base64,'+data.plots.bar;
      document.getElementById('plotGauge').src      ='data:image/png;base64,'+data.plots.gauge;
      document.getElementById('plotHistory').src    ='data:image/png;base64,'+data.plots.history;
      document.getElementById('plotComparison').src ='data:image/png;base64,'+data.plots.comparison;
      document.getElementById('plotHeatmap').src    ='data:image/png;base64,'+data.plots.heatmap;
      // auto-open plots dropdown
      const hdr=document.getElementById('plotsToggle');
      const bdy=document.getElementById('plotsBody');
      if(!hdr.classList.contains('open')){
        hdr.classList.add('open');bdy.classList.add('open');
      }
    }

    results.classList.add('visible');
  }
</script>
</body>
</html>"""

# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return HTML_TEMPLATE

@app.route('/analyze', methods=['POST'])
def analyze_upload():
    try:
        if 'image' not in request.files:
            return jsonify({'error':'No image provided'}),400
        file = request.files['image']
        if not file.filename or not allowed_file(file.filename):
            return jsonify({'error':'Invalid file type'}),400

        temp_path = r'D:\kannada_app\temp_upload.jpg'
        file.save(temp_path)
        image_data = open(temp_path,'rb').read()
        mime_type  = get_mime_type(secure_filename(file.filename))

        result = analyze_image(
            temp_path, use_groq=True,
            image_data=image_data, mime_type=mime_type,
            filename=file.filename
        )
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error':str(e)}),500

@app.route('/analyze_filename', methods=['POST'])
def analyze_filename():
    try:
        data     = request.get_json()
        filename = data.get('filename','').strip()
        if not filename:
            return jsonify({'error':'No filename provided'}),400
        if not filename.endswith('.jpg'):
            filename += '.jpg'

        img_path = os.path.join(IMG_PATH, filename)
        if not os.path.exists(img_path):
            return jsonify({'error':f'Image not found: {filename}'}),404

        stem     = os.path.splitext(filename)[0]
        lbl_file = os.path.join(LBL_PATH, stem+'.txt')
        kannada_word = None
        if os.path.exists(lbl_file):
            with open(lbl_file,'r',encoding='utf-8') as f:
                kannada_word = f.read().strip()

        result = analyze_image(img_path, use_groq=False, filename=filename)

        if kannada_word:
            result['kannada_text'] = kannada_word
            result['ocr_source']   = 'Dataset Label'
            from deep_translator import GoogleTranslator
            try:
                result['english_text'] = GoogleTranslator(
                    source='kn',target='en').translate(kannada_word)
            except:
                result['english_text'] = 'Translation failed'
            result['t_score'],result['t_traits'] = text_sentiment(
                kannada_word, result['english_text'])
            result['combined_score'] = round(
                (result['g_score']*0.6)+(result['t_score']*0.4),2)
            cs = result['combined_score']
            result['sentiment'] = 'POSITIVE' if cs>=0.5 else \
                                  'NEGATIVE' if cs<=-0.5 else 'NEUTRAL'

        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error':str(e)}),500

if __name__ == '__main__':
    print("Starting Kannada Sentiment Analyzer...")
    app.run(debug=True, host='0.0.0.0', port=5000)