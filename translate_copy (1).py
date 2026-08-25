import os
import sys
import json
import base64
import cv2
import numpy as np
import traceback
import io
from flask import Flask, request, jsonify, send_file
from groq import Groq

# Try importing optional libraries
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from scipy.special import softmax
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("[INFO] Transformers not available - using fallback sentiment")

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("[INFO] EasyOCR not available - using Groq for OCR")

try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_AVAILABLE = True
except ImportError:
    TRANSLATOR_AVAILABLE = False
    print("[INFO] GoogleTranslator not available")

# ── Configuration ─────────────────────────────────────────────
sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'

GROQ_API_KEY = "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"

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['JSON_AS_ASCII'] = False

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'}
client = Groq(api_key=GROQ_API_KEY)

TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
os.makedirs(TEMP_DIR, exist_ok=True)
TEMP_PATH = os.path.join(TEMP_DIR, 'temp_upload.jpg')

kannada_reader = None
if EASYOCR_AVAILABLE:
    try:
        print("[INFO] Loading EasyOCR for Kannada...")
        kannada_reader = easyocr.Reader(['kn', 'en'], gpu=False)
        print("[INFO] EasyOCR loaded successfully")
    except Exception as e:
        print(f"[WARNING] EasyOCR init failed: {e}")


# ── Metric Describers ─────────────────────────────────────────
def describe_baseline_angle(angle):
    if angle > 4.0:   return "Strongly rising — highly optimistic and motivated"
    elif angle > 1.5: return "Gently rising — positive and hopeful mindset"
    elif angle < -4.0:return "Strongly falling — fatigued or discouraged"
    elif angle < -1.5:return "Slightly declining — mild tiredness or low mood"
    else:             return "Level and steady — calm and emotionally balanced"

def describe_pressure(pressure):
    if pressure > 220:   return "Very heavy — intense stress or strong emotions"
    elif pressure > 185: return "Heavy — focused but noticeably tense"
    elif pressure > 155: return "Moderate — balanced, composed state of mind"
    elif pressure > 120: return "Light — relaxed and calm disposition"
    else:                return "Very light — highly reserved or introverted"

def describe_letter_size(size):
    if size > 35:    return "Large — outgoing, self-confident personality"
    elif size > 20:  return "Medium — well-adjusted and adaptable"
    elif size > 10:  return "Small — detail-oriented, careful thinker"
    else:            return "Very small — introspective or reserved nature"

def describe_density(density):
    if density > 0.35:   return "Very high — inner tension or mental busyness"
    elif density > 0.20: return "High — concentrated focus, some pressure"
    elif density > 0.08: return "Balanced — clear thinking, normal flow"
    else:                return "Low — relaxed, unhurried mental pace"

def describe_slant(slant):
    if slant > 25:    return "Strong rightward — emotionally expressive and open"
    elif slant > 10:  return "Mild rightward — sociable and communicative"
    elif slant < -25: return "Strong leftward — emotionally guarded or self-contained"
    elif slant < -10: return "Mild leftward — cautious and self-reliant"
    else:             return "Upright — logical, independent and self-controlled"

def build_graphology_narrative(angle, pressure, size, density, slant, personality=None):
    mood   = ("a rising baseline suggests an optimistic and energetic outlook"  if angle > 2.0
              else "a falling baseline indicates tiredness or mild pessimism"   if angle < -2.0
              else "a steady baseline reflects emotional balance and composure")
    stress = ("heavy pen pressure points to noticeable stress or strong emotional intensity" if pressure > 200
              else "light pressure conveys a calm and relaxed disposition" if pressure < 140
              else "balanced pressure reflects a stable and composed emotional state")
    sentence1 = f"The {mood}, while {stress}."

    size_txt  = ("Large letters indicate strong self-confidence"   if size > 30
                 else "Small letters reveal an introspective, detail-focused nature" if size < 12
                 else "Medium-sized letters suggest an adaptable, well-adjusted character")
    dens_txt  = ("high stroke density reflects inner tension" if density > 0.25
                 else "low stroke density points to a relaxed mental pace" if density < 0.08
                 else "balanced stroke density suggests mental clarity")
    slant_txt = ("The rightward slant shows openness and emotional expressiveness."  if slant > 15
                 else "The leftward slant suggests emotional guardedness."           if slant < -15
                 else "The near-vertical slant reflects logical, self-controlled thinking.")
    return f"{sentence1} {size_txt} and {dens_txt}. {slant_txt}"


# ══════════════════════════════════════════════════════════════
#   FORENSIC ANALYSIS ENGINE
# ══════════════════════════════════════════════════════════════

def compute_forensic_investigation(angle, pressure, size, density, slant,
                                   bilstm, g_score, text_sentiment, ocr_text):
    """
    Criminal Investigation Mode
    Returns deception_risk, duress_level, emotional_state, aggression_index,
    concealment_score, forensic_flags, investigation_summary
    """
    bp = bilstm or {}

    # ── Deception Risk (0-100) ────────────────────────────────
    # Deception → irregular pressure spikes, erratic slant, inconsistent baseline
    deception_score = 0
    if pressure > 200:           deception_score += 20
    if abs(slant) > 20:          deception_score += 15
    if abs(angle) > 4:           deception_score += 15
    if density > 0.30:           deception_score += 10
    if bp.get('mood_stability', 0.5) < 0.3:   deception_score += 15
    if bp.get('stress_level', 0) > 0.5:        deception_score += 15
    if bp.get('emotional_stability', 0.5) < 0.3: deception_score += 10
    deception_score = min(deception_score, 100)

    # ── Duress Level (0-100) ──────────────────────────────────
    # Under duress → very heavy pressure, falling baseline, high stress
    duress_score = 0
    if pressure > 210:           duress_score += 25
    if angle < -3:               duress_score += 20
    if density > 0.28:           duress_score += 15
    if bp.get('stress_level', 0) > 0.6:  duress_score += 25
    if bp.get('energy_level', 0.5) < 0.25: duress_score += 15
    duress_score = min(duress_score, 100)

    # ── Aggression Index (0-100) ──────────────────────────────
    # Aggression → heavy pressure, large letters, rightward slant
    aggression = 0
    if pressure > 185:           aggression += 20
    if size > 28:                aggression += 15
    if slant > 15:               aggression += 15
    if angle > 3:                aggression += 10
    if bp.get('stress_level', 0) > 0.5:       aggression += 20
    if bp.get('social_confidence', 0) > 0.5:   aggression += 10
    if text_sentiment == 'NEGATIVE':           aggression += 10
    aggression = min(aggression, 100)

    # ── Concealment Score (0-100) ─────────────────────────────
    # Hiding emotion → small letters, leftward slant, light pressure, upright writing
    concealment = 0
    if size < 14:                concealment += 20
    if slant < -10:              concealment += 20
    if pressure < 140:           concealment += 15
    if density < 0.08:           concealment += 15
    if bp.get('emotional_stability', 0.5) > 0.7: concealment += 15
    if bp.get('social_confidence', 0) < 0.2:      concealment += 15
    concealment = min(concealment, 100)

    # ── Emotional State Classification ────────────────────────
    if duress_score >= 60:
        emotional_state = "FEAR / DISTRESS"
        state_color = "#8b2635"
        state_icon  = "😰"
    elif aggression >= 60:
        emotional_state = "ANGER / AGGRESSION"
        state_color = "#c0392b"
        state_icon  = "😤"
    elif deception_score >= 55:
        emotional_state = "DECEPTIVE / GUARDED"
        state_color = "#6b4c9a"
        state_icon  = "🎭"
    elif concealment >= 55:
        emotional_state = "SUPPRESSED / CONCEALING"
        state_color = "#2c3e50"
        state_icon  = "🎭"
    elif g_score > 0.8:
        emotional_state = "CALM / COMPOSED"
        state_color = "#2d6a4f"
        state_icon  = "😌"
    else:
        emotional_state = "NEUTRAL / UNDETERMINED"
        state_color = "#7a6e5f"
        state_icon  = "😐"

    # ── Forensic Flags ────────────────────────────────────────
    flags = []
    if pressure > 205:
        flags.append({"icon":"⚡","label":"Extreme Pressure","detail":"Possible rage or forced writing","severity":"high"})
    if angle < -4:
        flags.append({"icon":"📉","label":"Severely Falling Baseline","detail":"Strong distress or exhaustion at time of writing","severity":"high"})
    if abs(slant) > 25:
        flags.append({"icon":"↗️","label":"Extreme Slant Deviation","detail":"Emotional dysregulation — either agitated or withdrawn","severity":"medium"})
    if density > 0.32:
        flags.append({"icon":"🔲","label":"Dense Ink Coverage","detail":"Mental overload or compulsive writing behaviour","severity":"medium"})
    if bp.get('mood_stability', 0.5) < 0.25:
        flags.append({"icon":"🌪️","label":"Unstable Mood Pattern","detail":"Erratic emotional swings detected in stroke rhythm","severity":"high"})
    if deception_score >= 55:
        flags.append({"icon":"🎭","label":"Deception Indicators Present","detail":"Multiple inconsistencies suggest possible concealment of true intent","severity":"high"})
    if duress_score >= 50:
        flags.append({"icon":"⚠️","label":"Possible Writing Under Duress","detail":"Pressure and baseline patterns consistent with coercion","severity":"high"})
    if concealment >= 55 and text_sentiment == 'NEGATIVE':
        flags.append({"icon":"🔒","label":"Emotional Suppression + Negative Content","detail":"Writer may be masking strong negative feelings","severity":"medium"})
    if not flags:
        flags.append({"icon":"✅","label":"No Critical Flags","detail":"No strong forensic markers of deception or duress detected","severity":"low"})

    # ── Investigation Summary (2 sentences) ──────────────────
    dominant = max([
        ("deception", deception_score),
        ("duress",    duress_score),
        ("aggression",aggression),
        ("concealment",concealment)
    ], key=lambda x: x[1])

    if dominant[1] < 25:
        inv_line1 = "The handwriting shows no significant forensic markers — the writer appears emotionally stable and authentic at the time of writing."
    elif dominant[0] == "deception":
        inv_line1 = f"The handwriting contains multiple deception indicators (score: {deception_score}/100) — irregular pressure distribution and inconsistent baseline angles suggest the writer may not be conveying their true emotional state."
    elif dominant[0] == "duress":
        inv_line1 = f"Strong duress markers are present (score: {duress_score}/100) — the falling baseline combined with extreme pen pressure is consistent with writing under stress, fear, or coercion."
    elif dominant[0] == "aggression":
        inv_line1 = f"Elevated aggression indicators detected (score: {aggression}/100) — bold strokes, heavy pressure, and forward-leaning slant suggest an agitated or confrontational emotional state at the time of writing."
    else:
        inv_line1 = f"Emotional suppression patterns detected (score: {concealment}/100) — restrained strokes and reduced letter size suggest the writer was actively controlling their emotional expression."

    high_flags = [f for f in flags if f["severity"] == "high"]
    if high_flags:
        inv_line2 = f"Priority investigation flags: {', '.join([f['label'] for f in high_flags[:3]])}. Forensic document examination recommended."
    else:
        inv_line2 = "No high-severity flags detected. Standard documentation and corroboration with other evidence advised."

    return {
        "deception_risk":    deception_score,
        "duress_level":      duress_score,
        "aggression_index":  aggression,
        "concealment_score": concealment,
        "emotional_state":   emotional_state,
        "state_color":       state_color,
        "state_icon":        state_icon,
        "forensic_flags":    flags,
        "investigation_summary": f"{inv_line1} {inv_line2}"
    }


def compute_forensic_mental_health(angle, pressure, size, density, slant,
                                   bilstm, g_score, text_sentiment, ocr_text):
    """
    Mental Health Screening Mode
    Returns depression_risk, anxiety_level, trauma_markers, resilience_score,
    intervention_urgency, clinical_flags, clinical_summary
    """
    bp = bilstm or {}

    # ── Depression Risk (0-100) ───────────────────────────────
    depression = 0
    if angle < -2:               depression += 25
    if pressure < 135:           depression += 20
    if size < 12:                depression += 15
    if density < 0.07:           depression += 10
    if bp.get('energy_level', 0.5) < 0.25:  depression += 20
    if bp.get('optimism', 0) < -0.3:         depression += 10
    if text_sentiment == 'NEGATIVE':         depression += 10  # softer — text may be neutral topic
    # cap but allow text to push it
    depression = min(depression, 100)

    # ── Anxiety Level (0-100) ─────────────────────────────────
    anxiety = 0
    if pressure > 195:           anxiety += 25
    if density > 0.28:           anxiety += 20
    if abs(slant) > 18:          anxiety += 15
    if bp.get('stress_level', 0) > 0.5:       anxiety += 25
    if bp.get('mood_stability', 0.5) < 0.35:  anxiety += 15
    anxiety = min(anxiety, 100)

    # ── Trauma Markers (0-100) ────────────────────────────────
    trauma = 0
    if angle < -4 and pressure > 195: trauma += 30
    if bp.get('emotional_stability', 0.5) < 0.2: trauma += 25
    if bp.get('mood_stability', 0.5) < 0.2:       trauma += 20
    if size < 10 and slant < -15:      trauma += 15
    if density > 0.35:                 trauma += 10
    trauma = min(trauma, 100)

    # ── Resilience Score (0-100, higher = better) ─────────────
    resilience = 50
    if angle > 2:                resilience += 15
    if bp.get('emotional_stability', 0.5) > 0.5: resilience += 15
    if bp.get('optimism', 0) > 0.3:               resilience += 10
    if bp.get('mood_stability', 0.5) > 0.5:       resilience += 10
    if text_sentiment == 'POSITIVE':               resilience += 10
    resilience = min(resilience, 100)

    # ── Intervention Urgency ──────────────────────────────────
    max_risk = max(depression, anxiety, trauma)
    if max_risk >= 70:
        urgency       = "HIGH — Immediate Support Recommended"
        urgency_color = "#8b2635"
        urgency_icon  = "🚨"
    elif max_risk >= 45:
        urgency       = "MODERATE — Professional Evaluation Advised"
        urgency_color = "#e8892a"
        urgency_icon  = "⚠️"
    else:
        urgency       = "LOW — Monitoring Only"
        urgency_color = "#2d6a4f"
        urgency_icon  = "✅"

    # ── Clinical Flags ────────────────────────────────────────
    flags = []
    if depression >= 50:
        flags.append({"icon":"🌧️","label":"Depressive Indicators","detail":"Falling baseline and reduced pen energy consistent with low mood or withdrawal","severity":"high" if depression>=70 else "medium"})
    if anxiety >= 50:
        flags.append({"icon":"⚡","label":"Anxiety Markers","detail":"Erratic pressure and high stroke density suggest heightened nervous arousal","severity":"high" if anxiety>=70 else "medium"})
    if trauma >= 40:
        flags.append({"icon":"🔴","label":"Possible Trauma Indicators","detail":"Combination of extreme pressure variance and unstable stroke rhythm may indicate trauma response","severity":"high" if trauma>=60 else "medium"})
    if resilience >= 70:
        flags.append({"icon":"💚","label":"High Resilience Observed","detail":"Rising baseline and consistent stroke energy suggest strong coping capacity","severity":"low"})
    if bp.get('energy_level', 0.5) < 0.2:
        flags.append({"icon":"🔋","label":"Very Low Energy Markers","detail":"Slow, weak strokes may indicate fatigue, burnout, or psychomotor slowdown","severity":"medium"})
    if bp.get('emotional_stability', 0.5) < 0.2 and bp.get('stress_level', 0) > 0.6:
        flags.append({"icon":"🌀","label":"Emotional Dysregulation","detail":"High stress combined with low emotional stability suggests difficulty managing emotions","severity":"high"})
    if not flags:
        flags.append({"icon":"✅","label":"No Clinical Flags","detail":"Handwriting shows no prominent mental health stress markers","severity":"low"})

    # ── Clinical Summary ──────────────────────────────────────
    dominant = max([
        ("depression", depression),
        ("anxiety",    anxiety),
        ("trauma",     trauma)
    ], key=lambda x: x[1])

    if dominant[1] < 30:
        clin_line1 = "The handwriting does not exhibit prominent mental health stress markers — the writer's stroke patterns suggest a relatively stable psychological state."
    elif dominant[0] == "depression":
        clin_line1 = f"The handwriting shows notable depressive indicators (risk score: {depression}/100) — a declining baseline, reduced pen pressure, and smaller letter formation are associated with low mood, withdrawal, or lack of motivation."
    elif dominant[0] == "anxiety":
        clin_line1 = f"Significant anxiety markers are present (score: {anxiety}/100) — elevated pen pressure, dense strokes, and irregular rhythm are consistent with a heightened state of nervous arousal or ongoing stress."
    else:
        clin_line1 = f"Possible trauma-related writing patterns detected (score: {trauma}/100) — extreme inconsistency in pressure and baseline alignment may reflect a dysregulated emotional state associated with past or ongoing distress."

    if max_risk >= 70:
        clin_line2 = f"Intervention urgency is HIGH. Resilience score: {resilience}/100. Recommend referral to a mental health professional for comprehensive evaluation."
    elif max_risk >= 45:
        clin_line2 = f"Moderate concern noted. Resilience score: {resilience}/100. Professional evaluation and regular monitoring are advised."
    else:
        clin_line2 = f"Overall risk is low. Resilience score: {resilience}/100. No immediate intervention required."

    return {
        "depression_risk":   depression,
        "anxiety_level":     anxiety,
        "trauma_markers":    trauma,
        "resilience_score":  resilience,
        "urgency":           urgency,
        "urgency_color":     urgency_color,
        "urgency_icon":      urgency_icon,
        "clinical_flags":    flags,
        "clinical_summary":  f"{clin_line1} {clin_line2}"
    }


# ── Personality Builders ──────────────────────────────────────
def build_personality_summary(angle, pressure, size, density, slant,
                               final_sentiment, personality=None):
    if angle > 4.0 and pressure > 185:
        s1 = "This person is highly driven and ambitious — they bring intense energy to everything they do and thrive under pressure."
    elif angle > 2.0 and pressure > 185:
        s1 = "This person carries a driven, ambitious energy — they approach life with enthusiasm and rarely back down from challenges."
    elif angle > 2.0:
        s1 = "This person has an optimistic, forward-looking nature — they tend to stay hopeful even when things get difficult."
    elif angle < -4.0 and pressure > 185:
        s1 = "This person seems to be carrying significant emotional weight — they may be experiencing stress, burnout, or inner conflict at the moment."
    elif angle < -2.0 and pressure > 185:
        s1 = "This person appears to be carrying emotional weight — they may be going through a period of stress or inner struggle."
    elif angle < -2.0:
        s1 = "This person tends to be introspective and cautious — they process emotions deeply before acting."
    elif pressure > 210:
        s1 = "This person writes with intense pressure, suggesting they feel things deeply — passion runs through everything they do."
    elif pressure < 130:
        s1 = "This person has a gentle, laid-back energy — they don't let things weigh them down and prefer a calm, unhurried pace of life."
    else:
        s1 = "This person is emotionally grounded and steady — they handle situations with calm and composure, rarely getting rattled."

    if size > 30 and slant > 15:
        s2 = "They are socially expressive and outgoing — naturally charismatic, comfortable in the spotlight, and great at connecting with others."
    elif size > 25 and slant > 10:
        s2 = "They are socially confident and expressive — comfortable in groups and natural at connecting with others."
    elif size > 25:
        s2 = "They are self-confident and assertive — they know their mind and aren't afraid to voice their opinions."
    elif size < 10:
        s2 = "They are deeply private and highly analytical — they think carefully before trusting others and find meaning in the smallest details."
    elif size < 12 and slant < -10:
        s2 = "They are deeply private and self-reliant — they think carefully before trusting others and value their personal space greatly."
    elif size < 12:
        s2 = "They are detail-oriented and thoughtful — the kind of person who notices what others overlook and thinks before they speak."
    elif density > 0.30:
        s2 = "They are mentally very active and intense — their mind is always running, often processing multiple thoughts at once."
    elif density > 0.20:
        s2 = "They are focused and determined — once they set their mind on something, they pursue it with concentration and persistence."
    elif slant > 15:
        s2 = "They are warm and emotionally open — they wear their heart on their sleeve and make others feel genuinely heard and welcome."
    elif slant < -15:
        s2 = "They are quietly self-contained — they prefer depth over breadth in relationships and guard their inner world carefully."
    elif final_sentiment == 'POSITIVE':
        s2 = "Overall, they radiate a warm and positive presence — people around them likely feel uplifted and at ease in their company."
    elif final_sentiment == 'NEGATIVE':
        s2 = "They may be going through a challenging phase right now — some patience and genuine support from those around them would go a long way."
    else:
        s2 = "They are balanced and adaptable — able to fit into different situations without losing their authentic sense of self."

    english_summary = f"{s1} {s2}"

    kannada_summary = ""
    try:
        resp = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{"role":"user","content":(
                "Translate the following English text into natural, fluent Kannada (ಕನ್ನಡ).\n"
                "Only return the Kannada translation. No English. No explanation. No markdown.\n\n"
                f"Text: {english_summary}"
            )}],
            max_tokens=300
        )
        kannada_summary = resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Kannada translation error] {e}")

    return english_summary, kannada_summary


# ── BiLSTM Graphology Analyzer ────────────────────────────────
class EnhancedBiLSTMGraphology:
    def __init__(self):
        self.sequence_length = 100
        self.feature_dim     = 12

    def extract_comprehensive_features(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        denoised  = cv2.fastNlMeansDenoising(gray, h=10)
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dist_transform = cv2.distanceTransform(cv2.bitwise_not(binary), cv2.DIST_L2, 5)
        skeleton  = self._zhang_suen_thinning(binary)
        strokes   = self._advanced_stroke_tracing(skeleton, dist_transform)
        features  = self._compute_stroke_features(strokes, dist_transform, binary)
        if len(features) < self.sequence_length:
            padding  = np.zeros((self.sequence_length - len(features), self.feature_dim))
            features = np.vstack([features, padding]) if len(features) > 0 else padding
        else:
            indices  = np.linspace(0, len(features)-1, self.sequence_length, dtype=int)
            features = features[indices]
        return features, skeleton, binary, dist_transform

    def _zhang_suen_thinning(self, img):
        skel    = np.zeros(img.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        temp    = img.copy()
        while True:
            eroded   = cv2.erode(temp, element)
            dilated  = cv2.dilate(eroded, element)
            temp_skel = cv2.subtract(temp, dilated)
            skel     = cv2.bitwise_or(skel, temp_skel)
            temp     = eroded.copy()
            if cv2.countNonZero(temp) == 0:
                break
        return skel

    def _advanced_stroke_tracing(self, skeleton, pressure_map):
        y_coords, x_coords = np.where(skeleton > 0)
        if len(y_coords) == 0:
            return []
        points = [(int(x), int(y), float(pressure_map[y, x]))
                  for x, y in zip(x_coords, y_coords)]
        points.sort(key=lambda p: (p[0], p[1]))
        strokes, current_stroke, max_gap = [], [points[0]], 15
        for i in range(1, len(points)):
            prev, curr = current_stroke[-1], points[i]
            dist = np.sqrt((curr[0]-prev[0])**2 + (curr[1]-prev[1])**2)
            if dist < max_gap:
                current_stroke.append(curr)
            else:
                if len(current_stroke) >= 5:
                    strokes.append(current_stroke)
                current_stroke = [curr]
        if len(current_stroke) >= 5:
            strokes.append(current_stroke)
        return strokes

    def _compute_stroke_features(self, strokes, pressure_map, binary):
        all_features = []
        all_y = [p[1] for stroke in strokes for p in stroke]
        baseline_y = np.mean(all_y) if all_y else 0
        for stroke in strokes:
            for i, (x, y, pressure) in enumerate(stroke):
                feat = np.zeros(self.feature_dim)
                feat[0] = x / binary.shape[1] if binary.shape[1] > 0 else 0
                feat[1] = y / binary.shape[0] if binary.shape[0] > 0 else 0
                feat[2] = min(pressure / 10.0, 1.0)
                if i > 0:
                    px, py, _ = stroke[i-1]
                    dist = np.sqrt((x-px)**2 + (y-py)**2)
                    feat[3] = min(dist/20.0, 1.0)
                    if i > 1:
                        ppx, ppy, _ = stroke[i-2]
                        pd = np.sqrt((px-ppx)**2 + (py-ppy)**2)
                        feat[4] = (dist - pd) / 10.0
                    if i < len(stroke)-1:
                        nx, ny, _ = stroke[i+1]
                        v1 = np.array([x-px, y-py])
                        v2 = np.array([nx-x, ny-y])
                        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                        if n1 > 0 and n2 > 0:
                            cos_a = np.dot(v1, v2) / (n1*n2)
                            feat[5] = np.arccos(np.clip(cos_a, -1, 1)) / np.pi
                count = sum(1 for (px2, py2, _) in stroke
                            if abs(px2-x) < 10 and abs(py2-y) < 10)
                feat[6] = min(count/20.0, 1.0)
                if i > 0:
                    px2, py2, _ = stroke[i-1]
                    dx, dy = x-px2, y-py2
                    if dx != 0:
                        feat[7] = np.arctan(dx/abs(dy))/(np.pi/2) if dy != 0 else 0
                lp = [p[2] for p in stroke[max(0,i-3):min(len(stroke),i+3)]]
                feat[8] = np.std(lp)/5.0 if len(lp) > 1 else 0
                feat[9] = i/len(stroke) if len(stroke) > 1 else 0
                feat[10] = (y-baseline_y)/binary.shape[0] if binary.shape[0] > 0 else 0
                if i > 2 and i < len(stroke)-2:
                    dirs = []
                    for j in range(i-2, i+2):
                        ddx = stroke[j+1][0]-stroke[j][0]
                        ddy = stroke[j+1][1]-stroke[j][1]
                        dirs.append(np.arctan2(ddy, ddx))
                    feat[11] = np.std(dirs)/np.pi
                all_features.append(feat)
        return np.array(all_features) if all_features else np.zeros((0, self.feature_dim))

    def _bilstm_style_analysis(self, features):
        fwd = self._analyze_sequence_trends(features)
        bwd = self._analyze_sequence_trends(features[::-1])
        return {
            'emotional_stability': (fwd['velocity_consistency']+bwd['velocity_consistency'])/2,
            'social_confidence':   (fwd['stroke_boldness']+bwd['stroke_boldness'])/2,
            'stress_level':        (fwd['pressure_variance']+bwd['pressure_variance'])/2,
            'optimism':            (fwd['baseline_trend']-bwd['baseline_trend'])/2,
            'creativity':          (fwd['curvature_complexity']+bwd['curvature_complexity'])/2,
            'attention_to_detail': fwd['precision'],
            'energy_level':        fwd['velocity_mean'],
            'mood_stability':      1-fwd['mood_swings']
        }

    def _analyze_sequence_trends(self, features):
        if len(features) == 0:
            return {'velocity_consistency':0.5,'stroke_boldness':0.5,'pressure_variance':0,
                    'baseline_trend':0,'curvature_complexity':0,'precision':0.5,
                    'velocity_mean':0.5,'mood_swings':0}
        velocities           = features[:,3]
        velocity_consistency = 1 - min(np.std(velocities)*3, 1)
        pressure_variance    = np.var(features[:,2])
        boldness             = np.mean(features[:,2])*0.6 + np.mean(features[:,8])*0.4
        baseline_devs        = features[:,10]
        if len(baseline_devs) > 10:
            x = np.arange(len(baseline_devs))
            slope = np.polyfit(x, baseline_devs, 1)[0] if np.std(x) > 0 else 0
            baseline_trend = -slope*10
        else:
            baseline_trend = 0
        return {
            'velocity_consistency': velocity_consistency,
            'stroke_boldness':      boldness,
            'pressure_variance':    pressure_variance,
            'baseline_trend':       baseline_trend,
            'curvature_complexity': np.mean(features[:,5])*0.5 + np.mean(features[:,11])*0.5,
            'precision':            1 - np.std(features[:,6]),
            'velocity_mean':        np.mean(velocities),
            'mood_swings':          np.var(features[:,4])
        }

    def analyze(self, image_path):
        try:
            features, skeleton, binary, pressure_map = \
                self.extract_comprehensive_features(image_path)
            personality = self._bilstm_style_analysis(features)
            angle    = personality['optimism'] * 10
            pressure = 100 + (personality['stress_level'] + personality['energy_level']) * 75
            size     = 15  + personality['social_confidence'] * 15
            density  = 0.1 + (personality['stress_level'] + personality['attention_to_detail']) * 0.15
            slant    = personality['creativity'] * 35
            sentiment_score = (
                personality['optimism'] * 0.3 +
                personality['emotional_stability'] * 0.25 -
                personality['stress_level'] * 0.25 +
                personality['energy_level'] * 0.2
            )
            traits = []
            if personality['optimism'] > 0.3:    traits.append("📈 Rising baseline → Optimistic outlook")
            elif personality['optimism'] < -0.3: traits.append("📉 Falling baseline → Pessimistic outlook")
            if personality['stress_level'] > 0.4:    traits.append("⚡ High pressure variance → Stressed/Tense")
            elif personality['stress_level'] < -0.2: traits.append("🌊 Consistent pressure → Calm/Relaxed")
            if personality['social_confidence'] > 0.3:    traits.append("💪 Bold strokes → Confident personality")
            elif personality['social_confidence'] < -0.3: traits.append("📝 Fine strokes → Reserved/Introverted")
            if personality['creativity'] > 0.3:    traits.append("🎨 Complex curves → Creative thinker")
            elif personality['creativity'] < -0.1: traits.append("📐 Straight strokes → Practical/Logical")
            if personality['emotional_stability'] > 0.3:    traits.append("🎯 Consistent rhythm → Emotionally stable")
            elif personality['emotional_stability'] < -0.3: traits.append("🌪️ Erratic patterns → Emotional volatility")
            if personality['energy_level'] > 0.6:   traits.append("⚡ Fast strokes → High energy")
            elif personality['energy_level'] < 0.3: traits.append("🐢 Slow strokes → Low energy/Thoughtful")
            if personality['attention_to_detail'] > 0.4: traits.append("🔍 Precise details → Detail-oriented")
            if not traits: traits.append("⚖️ Balanced patterns → Neutral disposition")
            af = round(float(angle),2); pf=round(float(pressure),2)
            sf = round(float(size),2);  df=round(float(density),4)
            sl = round(float(slant),2)
            return {
                'bilstm_personality': {k:round(float(v),3) for k,v in personality.items()},
                'angle':af,'pressure':pf,'size':sf,'density':df,'slant':sl,
                'angle_desc':    describe_baseline_angle(af),
                'pressure_desc': describe_pressure(pf),
                'size_desc':     describe_letter_size(sf),
                'density_desc':  describe_density(df),
                'slant_desc':    describe_slant(sl),
                'g_narrative':   build_graphology_narrative(af,pf,sf,df,sl,personality),
                'g_score':       round(float(sentiment_score*2),2),
                'g_traits':      traits,
                'feature_stats': {
                    'sequence_length': int(len([f for f in features if np.any(f!=0)])),
                    'avg_pressure':    round(float(np.mean(features[:,2])),3),
                    'avg_velocity':    round(float(np.mean(features[:,3])),3),
                    'stroke_count':    int(len(features)/10) if len(features)>0 else 0
                },
                'skeleton':skeleton,'binary':binary,'pressure_map':pressure_map,
                'method':'Enhanced BiLSTM (12-Dimensional)'
            }
        except Exception as e:
            print(f"[BiLSTM Error] {e}")
            return self._fallback_analysis(image_path)

    def _fallback_analysis(self, image_path):
        img  = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 5:
            return {'angle':0,'pressure':127,'size':20,'density':0.1,'slant':0,
                    'angle_desc':'Insufficient data','pressure_desc':'Insufficient data',
                    'size_desc':'Insufficient data','density_desc':'Insufficient data',
                    'slant_desc':'Insufficient data',
                    'g_narrative':'Not enough handwriting data to generate an insight.',
                    'g_score':0,'g_traits':['Insufficient data'],
                    'skeleton':thresh,'binary':thresh,'pressure_map':thresh,
                    'bilstm_personality':None,'feature_stats':{},'method':'Fallback (Error)'}
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90+angle) if angle < -45 else -angle
        af    = round(float(angle),2)
        dens  = round(float(np.count_nonzero(thresh)/thresh.size),4)
        return {'angle':af,'pressure':127,'size':20,'density':dens,'slant':0,
                'angle_desc':describe_baseline_angle(af),'pressure_desc':describe_pressure(127),
                'size_desc':describe_letter_size(20),'density_desc':describe_density(dens),
                'slant_desc':describe_slant(0),
                'g_narrative':build_graphology_narrative(af,127,20,dens,0),
                'g_score':1 if angle>2 else(-1 if angle<-2 else 0),
                'g_traits':['Basic analysis only'],
                'skeleton':thresh,'binary':thresh,'pressure_map':thresh,
                'bilstm_personality':None,'feature_stats':{},'method':'Traditional CV (Fallback)'}

graphology_analyzer = EnhancedBiLSTMGraphology()


# ── OCR & Translation ─────────────────────────────────────────
class OCRTranslator:
    def __init__(self):
        self.groq_client = client

    def extract_text(self, image_path, image_data=None, mime_type=None):
        results = {'kannada_text':'','english_text':'','confidence':'low',
                   'ocr_method':'None','notes':''}
        if EASYOCR_AVAILABLE and kannada_reader:
            try:
                ocr_result  = kannada_reader.readtext(image_path, detail=1)
                if ocr_result:
                    texts       = [item[1] for item in ocr_result]
                    confidences = [item[2] for item in ocr_result]
                    avg_conf    = np.mean(confidences) if confidences else 0
                    results['kannada_text'] = ' '.join(texts)
                    results['confidence']   = ('high' if avg_conf>0.8 else 'medium' if avg_conf>0.5 else 'low')
                    results['ocr_method']   = 'EasyOCR'
            except Exception as e:
                print(f"[OCR] EasyOCR failed: {e}")
        if not results['kannada_text'] and image_data:
            try:
                groq_result = self._groq_ocr(image_data, mime_type)
                results.update(groq_result)
                results['ocr_method'] = 'Groq Vision'
            except Exception as e:
                print(f"[OCR] Groq failed: {e}")
        return results

    def _groq_ocr(self, image_data, mime_type):
        image_b64 = base64.b64encode(image_data).decode('utf-8')
        response  = self.groq_client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":f"data:{mime_type};base64,{image_b64}"}},
                {"type":"text","text":(
                    "You are an expert in the Kannada language (ಕನ್ನಡ), including handwritten script.\n\n"
                    "Tasks:\n"
                    "1. Extract EVERY Kannada character exactly as written.\n"
                    "2. Provide a fluent, natural English translation.\n"
                    "3. Rate confidence: high / medium / low.\n"
                    "4. Add brief cultural/grammatical notes if relevant.\n\n"
                    "IMPORTANT: Mark unclear characters with [?].\n\n"
                    "Respond ONLY in this exact JSON format, no extra text:\n"
                    '{\n'
                    '  "extracted_kannada": "exact Kannada text",\n'
                    '  "english_translation": "fluent English translation",\n'
                    '  "confidence": "high/medium/low",\n'
                    '  "notes": "notes or empty string"\n'
                    '}'
                )}
            ]}],
            max_tokens=1024
        )
        text = response.choices[0].message.content.strip()
        if text.startswith("```"):
            parts = text.split("```")
            text  = parts[1] if len(parts) > 1 else text
            if text.startswith("json"):
                text = text[4:]
        result = json.loads(text.strip())
        return {'kannada_text':result.get('extracted_kannada',''),
                'english_text':result.get('english_translation',''),
                'confidence':  result.get('confidence','low'),
                'notes':       result.get('notes','')}

    def translate(self, text, source='kn', target='en'):
        if not text:
            return ''
        if TRANSLATOR_AVAILABLE:
            try:
                return GoogleTranslator(source=source, target=target).translate(text)
            except Exception as e:
                print(f"[Translate] Google failed: {e}")
        return text

ocr_translator = OCRTranslator()


# ── Sentiment Analysis ────────────────────────────────────────
class TextSentimentAnalyzer:
    def __init__(self):
        self.model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
        self.tokenizer  = None
        self.model      = None
        if TRANSFORMERS_AVAILABLE:
            try:
                print("[Sentiment] Loading XLM-RoBERTa...")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model     = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                print("[Sentiment] Loaded!")
            except Exception as e:
                print(f"[Sentiment] Load error: {e}")

    def predict(self, text):
        if not self.model or not text.strip():
            return self._fallback(text)
        try:
            encoded = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
            output  = self.model(**encoded)
            scores  = softmax(output[0][0].detach().numpy())
            labels  = ['Negative','Neutral','Positive']
            ranking = np.argsort(scores)[::-1]
            label   = labels[ranking[0]]
            conf    = scores[ranking[0]]
            score   = {'Negative':-2,'Neutral':0,'Positive':2}[label] * (0.5+0.5*conf)
            traits  = [f"XLM-RoBERTa: {label} ({conf:.1%})",
                       f"Neg={scores[0]:.2f}, Neu={scores[1]:.2f}, Pos={scores[2]:.2f}"]
            return round(score,2), traits, label.upper()
        except:
            return self._fallback(text)

    def _fallback(self, text):
        pos = ['ಸಂತೋಷ','ಪ್ರೀತಿ','ಒಳ್ಳೆಯ','happy','joy','good','great','excellent','love']
        neg = ['ದುಃಖ','ಕೋಪ','ಕಷ್ಟ','sad','anger','bad','terrible','hate','worst']
        sc  = sum(1 for w in pos if w in text.lower()) - sum(1 for w in neg if w in text.lower())
        sent = 'POSITIVE' if sc>0 else 'NEGATIVE' if sc<0 else 'NEUTRAL'
        tr   = ([f"Positive keywords: +{sc}"] if sc>0
                else [f"Negative keywords: {sc}"] if sc<0
                else ["No strong sentiment keywords"])
        return sc, tr, sent

sentiment_analyzer = TextSentimentAnalyzer()


# ── Helpers ───────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_mime_type(filename):
    ext = filename.rsplit('.', 1)[1].lower()
    return {'jpg':'image/jpeg','jpeg':'image/jpeg','png':'image/png'}.get(ext,'image/jpeg')

def img_to_b64(path):
    with open(path,'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def encode_img(img):
    if len(img.shape) == 2:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    _, buf = cv2.imencode('.jpg', img)
    return base64.b64encode(buf).decode('utf-8')

def normalize_img(img):
    if img.dtype != np.uint8:
        img = (img/img.max()*255).astype(np.uint8) if img.max()>0 else img.astype(np.uint8)
    return img


# ── Main Analysis Pipeline ────────────────────────────────────
def analyze_image(img_path, image_data=None, mime_type=None):
    print(f"\n{'='*50}\nAnalyzing: {os.path.basename(img_path)}\n{'='*50}")

    g_result   = graphology_analyzer.analyze(img_path)
    ocr_result = ocr_translator.extract_text(img_path, image_data, mime_type)
    if ocr_result['kannada_text'] and not ocr_result['english_text']:
        ocr_result['english_text'] = ocr_translator.translate(ocr_result['kannada_text'])

    combined_text = f"{ocr_result['kannada_text']} {ocr_result['english_text']}".strip()
    t_score, t_traits, text_sentiment = sentiment_analyzer.predict(combined_text)

    conf_map = {'high':1.0,'medium':0.6,'low':0.3}
    twf      = conf_map.get(ocr_result['confidence'], 0.3)
    if not ocr_result['kannada_text'].strip():
        twf = 0.0
    wg = 0.6 + (0.4*(1-twf))
    wt = 0.4 * twf
    total = wg + wt
    wg /= total; wt /= total

    combined_score  = round((g_result['g_score']*wg) + (t_score*wt), 2)
    if ocr_result['confidence'] == 'high' and text_sentiment != 'NEUTRAL':
        final_sentiment = text_sentiment
    else:
        final_sentiment = ('POSITIVE' if combined_score >= 0.5
                           else 'NEGATIVE' if combined_score <= -0.5 else 'NEUTRAL')

    personality_en, personality_kn = build_personality_summary(
        g_result['angle'], g_result['pressure'], g_result['size'],
        g_result['density'], g_result['slant'], final_sentiment,
        g_result.get('bilstm_personality')
    )

    # Both forensic modes
    forensic_investigation = compute_forensic_investigation(
        g_result['angle'], g_result['pressure'], g_result['size'],
        g_result['density'], g_result['slant'],
        g_result.get('bilstm_personality'), g_result['g_score'],
        text_sentiment, combined_text
    )
    forensic_mental_health = compute_forensic_mental_health(
        g_result['angle'], g_result['pressure'], g_result['size'],
        g_result['density'], g_result['slant'],
        g_result.get('bilstm_personality'), g_result['g_score'],
        text_sentiment, combined_text
    )

    return {
        'kannada_text':   ocr_result['kannada_text'],
        'english_text':   ocr_result['english_text'],
        'ocr_confidence': ocr_result['confidence'],
        'ocr_method':     ocr_result['ocr_method'],
        'ocr_notes':      ocr_result.get('notes',''),

        'angle':af         if (af:=g_result['angle'])     or True else None,
        'pressure':        g_result['pressure'],
        'size':            g_result['size'],
        'density':         g_result['density'],
        'slant':           g_result['slant'],
        'angle_desc':      g_result['angle_desc'],
        'pressure_desc':   g_result['pressure_desc'],
        'size_desc':       g_result['size_desc'],
        'density_desc':    g_result['density_desc'],
        'slant_desc':      g_result['slant_desc'],
        'g_narrative':     g_result['g_narrative'],

        'personality_summary_en': personality_en,
        'personality_summary_kn': personality_kn,

        'g_score':            g_result['g_score'],
        'g_traits':           g_result['g_traits'],
        'graphology_method':  g_result['method'],
        'bilstm_personality': g_result['bilstm_personality'],
        'feature_stats':      g_result['feature_stats'],

        't_score':         t_score,
        't_traits':        t_traits,
        'text_sentiment':  text_sentiment,
        'combined_score':  combined_score,
        'final_sentiment': final_sentiment,
        'fusion_weights':  {'graphology':round(wg,2),'text':round(wt,2)},

        'forensic_investigation': forensic_investigation,
        'forensic_mental_health': forensic_mental_health,

        'original_image': img_to_b64(img_path),
        'skeleton_image': encode_img(normalize_img(g_result['skeleton'])),
        'binary_image':   encode_img(g_result['binary']),
        'pressure_map':   encode_img(normalize_img(g_result['pressure_map']))
    }


# ── TTS Route ─────────────────────────────────────────────────
@app.route('/tts', methods=['POST'])
def tts():
    try:
        from gtts import gTTS
        data = request.get_json()
        text = (data or {}).get('text', '').strip()
        lang = (data or {}).get('lang', 'kn').strip()
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        tts_obj  = gTTS(text=text, lang=lang, slow=False)
        audio_fp = io.BytesIO()
        tts_obj.write_to_fp(audio_fp)
        audio_fp.seek(0)
        return send_file(audio_fp, mimetype='audio/mpeg',
                         as_attachment=False, download_name='tts.mp3')
    except ImportError:
        return jsonify({'error': 'gTTS not installed. Run: pip install gTTS'}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ── HTML Template ─────────────────────────────────────────────
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ForensicScript — Handwriting Intelligence</title>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Serif+Kannada:wght@400;600&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root{
      --ink:#1a1208; --paper:#faf7f2; --parchment:#f0ebe0;
      --saffron:#e8892a; --deep-red:#8b2635; --gold:#c9933a;
      --muted:#7a6e5f; --border:#d4c9b5;
      --bilstm:#2d6a4f; --ai:#6b4c9a; --ocr:#e76f51;
      --invest:#1a3a5c; --mental:#2d6a4f;
      --flag-high:#8b2635; --flag-med:#c9933a; --flag-low:#2d6a4f;
    }
    *{box-sizing:border-box;margin:0;padding:0;}
    body{font-family:'DM Sans',sans-serif;background:var(--paper);color:var(--ink);line-height:1.6;}
    .container{max-width:1200px;margin:0 auto;padding:2rem;}

    /* ── Header ── */
    header{text-align:center;padding:2rem 0;border-bottom:2px solid var(--border);margin-bottom:2rem;}
    h1{font-size:2.4rem;margin-bottom:.4rem;letter-spacing:-.5px;}
    h1 em{color:var(--saffron);font-style:normal;}
    .subtitle{color:var(--muted);font-size:1rem;}
    .badges{margin-top:.8rem;display:flex;gap:8px;justify-content:center;flex-wrap:wrap;}
    .badge{padding:4px 14px;border-radius:20px;font-size:.75rem;font-weight:600;}
    .badge.bilstm{background:rgba(45,106,79,.1);color:var(--bilstm);border:1px solid var(--bilstm);}
    .badge.ocr   {background:rgba(231,111,81,.1);color:var(--ocr);  border:1px solid var(--ocr);}
    .badge.ai    {background:rgba(107,76,154,.1);color:var(--ai);   border:1px solid var(--ai);}
    .badge.inv   {background:rgba(26,58,92,.1);  color:var(--invest);border:1px solid var(--invest);}
    .badge.mh    {background:rgba(45,106,79,.1); color:var(--mental);border:1px solid var(--mental);}

    /* ── Mode Toggle ── */
    .mode-toggle{display:flex;gap:0;border:2px solid var(--border);border-radius:12px;overflow:hidden;
      margin-bottom:2rem;width:100%;}
    .mode-btn{flex:1;padding:1rem;border:none;background:var(--parchment);cursor:pointer;
      font-family:'DM Sans',sans-serif;font-size:.95rem;font-weight:500;color:var(--muted);
      transition:all .25s;display:flex;align-items:center;justify-content:center;gap:.5rem;}
    .mode-btn:first-child{border-right:1px solid var(--border);}
    .mode-btn.active.invest{background:var(--invest);color:#fff;}
    .mode-btn.active.mental{background:var(--mental);color:#fff;}
    .mode-btn:hover:not(.active){background:#e8e2d8;}

    /* ── Upload ── */
    .upload-section{background:var(--parchment);border:2px dashed var(--border);border-radius:16px;
      padding:3rem;text-align:center;margin-bottom:2rem;cursor:pointer;transition:all .3s;}
    .upload-section:hover,.upload-section.dragover{border-color:var(--saffron);background:#f5ede0;}
    #fileInput{display:none;}
    .btn{background:var(--ink);color:var(--paper);border:none;padding:1rem 2rem;border-radius:8px;
      font-size:1rem;cursor:pointer;width:100%;transition:all .3s;font-family:'DM Sans',sans-serif;
      margin-bottom:2rem;}
    .btn:hover:not(:disabled){background:#2e2416;transform:translateY(-2px);}
    .btn:disabled{opacity:.5;cursor:not-allowed;}

    /* ── TTS buttons ── */
    .btn-tts{display:inline-flex;align-items:center;gap:6px;padding:6px 16px;border-radius:20px;
      border:1.5px solid var(--saffron);background:rgba(232,137,42,.08);color:var(--saffron);
      font-size:.85rem;font-weight:500;cursor:pointer;transition:all .2s;white-space:nowrap;}
    .btn-tts:hover,.btn-tts.playing{background:var(--saffron);color:var(--paper);}
    .btn-tts.loading{opacity:.7;pointer-events:none;}
    .tts-spin{width:10px;height:10px;border:1.5px solid rgba(232,137,42,.4);
      border-top-color:var(--saffron);border-radius:50%;
      animation:spin .7s linear infinite;display:none;}
    .btn-tts.loading .tts-spin{display:inline-block;}
    @keyframes spin{to{transform:rotate(360deg);}}

    /* ── Results ── */
    .results{display:none;margin-top:2rem;}
    .results.active{display:block;animation:fadeIn .5s;}
    @keyframes fadeIn{from{opacity:0;transform:translateY(20px);}to{opacity:1;transform:translateY(0);}}

    /* Sentiment Banner */
    .sentiment-banner{border-radius:16px;padding:1.5rem 2rem;text-align:center;margin-bottom:1.5rem;border:3px solid;}
    .sentiment-banner.positive{background:rgba(45,106,79,.1);border-color:var(--bilstm);color:var(--bilstm);}
    .sentiment-banner.negative{background:rgba(139,38,53,.1);border-color:var(--deep-red);color:var(--deep-red);}
    .sentiment-banner.neutral {background:rgba(201,147,58,.1);border-color:var(--gold);color:var(--gold);}
    .sentiment-emoji{font-size:3rem;margin-bottom:.4rem;}
    .sentiment-label{font-size:1.8rem;font-weight:bold;}
    .sentiment-score{font-size:1rem;margin-top:.3rem;opacity:.8;}

    /* Personality Card */
    .ps-card{background:linear-gradient(135deg,rgba(45,106,79,.06),rgba(107,76,154,.04));
      border:2px solid rgba(45,106,79,.25);border-radius:16px;overflow:hidden;margin-bottom:1.5rem;}
    .ps-header{background:linear-gradient(90deg,rgba(45,106,79,.12),rgba(107,76,154,.08));
      padding:.9rem 1.5rem;border-bottom:1px solid rgba(45,106,79,.15);}
    .ps-title{font-size:.75rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--bilstm);}
    .ps-body{padding:1.5rem;}
    .ps-english{font-size:1rem;line-height:1.85;color:var(--ink);margin-bottom:1rem;}
    .ps-kn-block{background:var(--parchment);border-left:4px solid var(--saffron);
      border-radius:0 10px 10px 0;padding:.9rem 1.2rem;margin-bottom:1rem;}
    .ps-kn-label{font-size:.65rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
      color:var(--saffron);margin-bottom:.4rem;}
    .ps-kn-text{font-family:'Noto Serif Kannada',serif;font-size:1.1rem;line-height:2;color:var(--ink);}
    .ps-tts-row{display:flex;gap:.75rem;flex-wrap:wrap;margin-top:.5rem;}

    /* ════════ FORENSIC PANELS ════════ */
    .forensic-panel{display:none;}
    .forensic-panel.active{display:block;}

    /* Forensic State Card */
    .fs-state-card{border-radius:16px;padding:1.5rem 2rem;margin-bottom:1.5rem;
      border:3px solid;text-align:center;}
    .fs-state-icon{font-size:3rem;margin-bottom:.4rem;}
    .fs-state-label{font-size:1.7rem;font-weight:700;letter-spacing:.5px;}
    .fs-summary{font-size:.95rem;line-height:1.7;margin-top:.8rem;opacity:.85;}

    /* Gauge Grid */
    .gauge-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1rem;margin-bottom:1.5rem;}
    .gauge-card{background:white;border:1px solid var(--border);border-radius:12px;padding:1.2rem;text-align:center;}
    .gauge-label{font-size:.7rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:.6rem;font-weight:600;}
    .gauge-ring{position:relative;width:90px;height:90px;margin:0 auto .5rem;}
    .gauge-ring svg{transform:rotate(-90deg);}
    .gauge-ring circle{fill:none;stroke-width:8;stroke-linecap:round;}
    .gauge-ring .bg{stroke:#f0ebe0;}
    .gauge-ring .fg{transition:stroke-dashoffset .8s ease;}
    .gauge-num{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);
      font-size:1.25rem;font-weight:700;font-family:'DM Mono',monospace;}
    .gauge-desc{font-size:.78rem;color:var(--muted);line-height:1.4;}

    /* Forensic Flags */
    .flags-section{margin-bottom:1.5rem;}
    .flags-title{font-size:.75rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em;
      color:var(--muted);margin-bottom:.8rem;}
    .flag-item{display:flex;align-items:flex-start;gap:.8rem;padding:.9rem 1.1rem;
      border-radius:10px;margin-bottom:.5rem;border:1.5px solid;}
    .flag-item.high  {background:rgba(139,38,53,.05); border-color:rgba(139,38,53,.3);}
    .flag-item.medium{background:rgba(201,147,58,.05); border-color:rgba(201,147,58,.35);}
    .flag-item.low   {background:rgba(45,106,79,.05);  border-color:rgba(45,106,79,.3);}
    .flag-icon{font-size:1.2rem;flex-shrink:0;margin-top:.1rem;}
    .flag-label{font-weight:600;font-size:.9rem;color:var(--ink);}
    .flag-detail{font-size:.82rem;color:var(--muted);margin-top:.15rem;line-height:1.45;}
    .flag-sev{font-size:.65rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;
      padding:2px 8px;border-radius:10px;margin-left:auto;flex-shrink:0;align-self:flex-start;}
    .sev-high{background:rgba(139,38,53,.15);color:var(--deep-red);}
    .sev-medium{background:rgba(201,147,58,.15);color:var(--gold);}
    .sev-low{background:rgba(45,106,79,.15);color:var(--bilstm);}

    /* Urgency bar (mental health) */
    .urgency-bar{border-radius:12px;padding:1rem 1.5rem;margin-bottom:1.5rem;
      display:flex;align-items:center;gap:1rem;border:2px solid;}

    /* Sections & layout */
    .section{margin-bottom:1.5rem;}
    .section-title{font-size:1.1rem;font-weight:600;margin-bottom:.9rem;
      display:flex;align-items:center;gap:.5rem;}
    .grid-2{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;}
    @media(max-width:768px){.grid-2{grid-template-columns:1fr;}}
    .card{background:white;border:1px solid var(--border);border-radius:12px;overflow:hidden;
      box-shadow:0 2px 8px rgba(0,0,0,.05);}
    .card-header{background:var(--parchment);padding:.9rem 1rem;font-weight:600;font-size:.85rem;
      text-transform:uppercase;letter-spacing:.5px;color:var(--muted);
      border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;}
    .card-body{padding:1.3rem;}

    .text-display{font-size:1.2rem;line-height:1.8;min-height:55px;}
    .kannada-text{font-family:'Noto Serif Kannada',serif;color:var(--ink);}
    .english-text{color:var(--muted);font-style:italic;}

    .narrative-card{background:linear-gradient(135deg,rgba(232,137,42,.07),rgba(201,147,58,.04));
      border:1.5px solid rgba(232,137,42,.28);border-radius:14px;padding:1.1rem 1.4rem;margin-bottom:1.5rem;}
    .narrative-card .nc-head{font-size:.7rem;font-weight:600;letter-spacing:.08em;
      text-transform:uppercase;color:var(--saffron);margin-bottom:.5rem;}
    .narrative-card p{font-size:.97rem;line-height:1.8;color:var(--ink);font-style:italic;}

    .metric-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1rem;}
    .metric{padding:.9rem;background:var(--parchment);border-radius:8px;border:1px solid var(--border);}
    .metric-label{font-size:.67rem;color:var(--muted);text-transform:uppercase;
      letter-spacing:.05em;margin-bottom:.35rem;}
    .metric-text{font-size:.85rem;color:var(--ink);font-weight:500;line-height:1.4;}
    .metric-num{font-size:.67rem;color:#bbb;font-family:'DM Mono',monospace;margin-top:.25rem;}

    .personality-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:1rem;}
    .personality-item{display:flex;justify-content:space-between;align-items:center;
      padding:.9rem;background:var(--parchment);border-radius:8px;}
    .personality-name{font-size:.88rem;color:var(--muted);}
    .personality-value{font-size:1.15rem;font-weight:bold;font-family:monospace;}
    .personality-value.positive{color:var(--bilstm);}
    .personality-value.negative{color:var(--deep-red);}

    .traits{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.5rem;}
    .trait{padding:.4rem .9rem;border-radius:20px;font-size:.82rem;
      background:var(--paper);border:1px solid var(--border);}
    .trait.bilstm{border-color:var(--bilstm);color:var(--bilstm);background:rgba(45,106,79,.05);}
    .trait.ai    {border-color:var(--ai);    color:var(--ai);    background:rgba(107,76,154,.05);}

    .image-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1rem 0;}
    @media(max-width:1024px){.image-grid{grid-template-columns:repeat(2,1fr);}}
    .image-box img{width:100%;height:180px;object-fit:contain;
      background:var(--parchment);border-radius:8px;padding:.5rem;}
    .image-label{text-align:center;font-size:.78rem;color:var(--muted);margin-top:.4rem;}

    .fusion-bar{height:12px;border-radius:6px;display:flex;overflow:hidden;
      margin:1rem 0;background:var(--border);}
    .fusion-segment{height:100%;transition:width .5s;}
    .fusion-segment.graphology{background:var(--saffron);}
    .fusion-segment.text{background:var(--ai);}

    .confidence-badge{display:inline-block;padding:3px 10px;border-radius:10px;
      font-size:.72rem;font-weight:600;text-transform:uppercase;}
    .conf-high{background:rgba(45,106,79,.2);color:var(--bilstm);}
    .conf-medium{background:rgba(201,147,58,.2);color:var(--gold);}
    .conf-low{background:rgba(139,38,53,.2);color:var(--deep-red);}

    .loading-overlay{position:fixed;top:0;left:0;right:0;bottom:0;
      background:rgba(250,247,242,.92);display:none;justify-content:center;
      align-items:center;flex-direction:column;z-index:1000;}
    .loading-overlay.active{display:flex;}
    .spinner-large{width:55px;height:55px;border:4px solid var(--border);
      border-top-color:var(--saffron);border-radius:50%;animation:spin 1s linear infinite;}
    .loading-text{margin-top:1rem;color:var(--muted);font-size:1rem;}

    /* divider */
    .divider{height:1px;background:var(--border);margin:1.5rem 0;}
  </style>
</head>
<body>

<div class="loading-overlay" id="loadingOverlay">
  <div class="spinner-large"></div>
  <div class="loading-text">Processing with BiLSTM + OCR…</div>
</div>

<div class="container">
  <header>
    <h1>🧠 <em>ForensicScript</em></h1>
    <p class="subtitle">Handwriting Intelligence · Graphology · OCR · Forensic Analysis</p>
    <div class="badges">
      <span class="badge bilstm">BiLSTM 12-Features</span>
      <span class="badge ocr">EasyOCR + Groq</span>
      <span class="badge ai">XLM-RoBERTa</span>
      <span class="badge inv">🔍 Criminal Investigation</span>
      <span class="badge mh">🧬 Mental Health Screen</span>
    </div>
  </header>

  <!-- Mode Toggle -->
  <div class="mode-toggle">
    <button class="mode-btn invest active" id="btnInvest" onclick="setMode('invest')">
      🔍 Criminal Investigation Mode
    </button>
    <button class="mode-btn mental" id="btnMental" onclick="setMode('mental')">
      🧬 Mental Health Screening Mode
    </button>
  </div>

  <!-- Upload -->
  <div class="upload-section" id="dropZone">
    <h2>📤 Drop Kannada Handwriting Here</h2>
    <p style="color:var(--muted);margin-top:.5rem;">or click to browse · JPG, PNG, WEBP, BMP</p>
    <input type="file" id="fileInput" accept="image/*">
  </div>
  <button class="btn" id="analyzeBtn" disabled onclick="analyze()">
    Analyze Handwriting
  </button>

  <!-- ═══ RESULTS ═══ -->
  <div class="results" id="results">

    <!-- Sentiment Banner -->
    <div class="sentiment-banner" id="sentimentBanner">
      <div class="sentiment-emoji" id="sentimentEmoji">😐</div>
      <div class="sentiment-label"  id="sentimentLabel">NEUTRAL</div>
      <div class="sentiment-score"  id="sentimentScore">Combined Score: 0.0</div>
    </div>

    <!-- Personality Summary -->
    <div class="ps-card">
      <div class="ps-header"><div class="ps-title">🧠 Who is this person?</div></div>
      <div class="ps-body">
        <p class="ps-english" id="psSummaryEn">—</p>
        <div class="ps-kn-block">
          <div class="ps-kn-label">ಕನ್ನಡದಲ್ಲಿ · In Kannada</div>
          <p class="ps-kn-text" id="psSummaryKn">—</p>
        </div>
        <div class="ps-tts-row">
          <button class="btn-tts" id="ttsEnBtn" onclick="speakSummary('en')" style="display:none;">
            <div class="tts-spin"></div><span id="ttsEnLabel">🔊 Listen in English</span>
          </button>
          <button class="btn-tts" id="ttsKnBtn" onclick="speakSummary('kn')" style="display:none;">
            <div class="tts-spin"></div><span id="ttsKnLabel">🔊 ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ</span>
          </button>
        </div>
        <audio id="ttsSummaryPlayer" controls style="display:none;width:100%;margin-top:.75rem;accent-color:var(--saffron);"></audio>
      </div>
    </div>

    <div class="divider"></div>

    <!-- ══════════ FORENSIC PANEL: INVESTIGATION ══════════ -->
    <div class="forensic-panel active" id="panelInvest">
      <div class="section-title">🔍 Criminal Investigation Analysis</div>

      <!-- Emotional State -->
      <div class="fs-state-card" id="invStateCard">
        <div class="fs-state-icon" id="invStateIcon">😐</div>
        <div class="fs-state-label" id="invStateLabel">NEUTRAL</div>
        <div class="fs-summary" id="invSummary">—</div>
      </div>

      <!-- Gauge Row -->
      <div class="gauge-grid" id="invGaugeGrid"></div>

      <!-- Flags -->
      <div class="flags-section">
        <div class="flags-title">⚠️ Forensic Flags</div>
        <div id="invFlags"></div>
      </div>
    </div>

    <!-- ══════════ FORENSIC PANEL: MENTAL HEALTH ══════════ -->
    <div class="forensic-panel" id="panelMental">
      <div class="section-title">🧬 Mental Health Screening</div>

      <!-- Urgency bar -->
      <div class="urgency-bar" id="mhUrgencyBar">
        <span id="mhUrgencyIcon" style="font-size:1.5rem;"></span>
        <div>
          <div style="font-weight:700;font-size:1rem;" id="mhUrgencyText">—</div>
          <div style="font-size:.82rem;opacity:.8;margin-top:.15rem;">Intervention Urgency Assessment</div>
        </div>
      </div>

      <!-- Gauge Row -->
      <div class="gauge-grid" id="mhGaugeGrid"></div>

      <!-- Clinical Flags -->
      <div class="flags-section">
        <div class="flags-title">🩺 Clinical Indicators</div>
        <div id="mhFlags"></div>
        <!-- Clinical summary -->
        <div style="margin-top:1rem;background:var(--parchment);border-radius:10px;padding:1rem 1.2rem;
             border-left:4px solid var(--mental);font-size:.92rem;line-height:1.75;" id="mhClinSummary"></div>
      </div>
    </div>

    <div class="divider"></div>

    <!-- OCR & Translation -->
    <div class="section">
      <div class="section-title">📝 OCR &amp; Translation</div>
      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <span>Kannada Text &nbsp;<span class="confidence-badge" id="ocrConfidence">low</span></span>
            <button class="btn-tts" id="ttsOcrBtn" onclick="speakOcr()" style="display:none;">
              <div class="tts-spin"></div><span id="ttsOcrLabel">🔊 Listen</span>
            </button>
          </div>
          <div class="card-body">
            <div class="text-display kannada-text" id="kannadaText">—</div>
            <audio id="ttsOcrPlayer" controls style="display:none;width:100%;margin-top:.75rem;accent-color:var(--saffron);"></audio>
            <div style="margin-top:.5rem;font-size:.78rem;color:var(--muted);">Method: <span id="ocrMethod">—</span></div>
          </div>
        </div>
        <div class="card">
          <div class="card-header">
            <span>English Translation</span>
            <button class="btn-tts" id="ttsEngBtn" onclick="speakEnglish()" style="display:none;">
              <div class="tts-spin"></div><span id="ttsEngLabel">🔊 Listen</span>
            </button>
          </div>
          <div class="card-body">
            <div class="text-display english-text" id="englishText">—</div>
            <audio id="ttsEngPlayer" controls style="display:none;width:100%;margin-top:.75rem;accent-color:var(--saffron);"></audio>
          </div>
        </div>
      </div>
    </div>

    <!-- Narrative -->
    <div class="narrative-card">
      <div class="nc-head">🖊 Handwriting Personality Insight</div>
      <p id="narrativeText">—</p>
    </div>

    <!-- Visual Analysis -->
    <div class="section">
      <div class="section-title">🔍 Visual Analysis</div>
      <div class="image-grid">
        <div class="image-box"><img id="imgOriginal" src="" alt="Original"><div class="image-label">Original</div></div>
        <div class="image-box"><img id="imgSkeleton" src="" alt="Skeleton"><div class="image-label">BiLSTM Skeleton</div></div>
        <div class="image-box"><img id="imgBinary"   src="" alt="Binary"><div class="image-label">Binary</div></div>
        <div class="image-box"><img id="imgPressure" src="" alt="Pressure"><div class="image-label">Pressure Map</div></div>
      </div>
    </div>

    <!-- BiLSTM Personality -->
    <div class="section" id="personalitySection">
      <div class="section-title">🧬 BiLSTM 8-Dimensional Personality Profile</div>
      <div class="card"><div class="card-body">
        <div class="personality-grid" id="personalityGrid"></div>
      </div></div>
    </div>

    <!-- Handwriting Metrics -->
    <div class="section">
      <div class="section-title">📊 Handwriting Metrics</div>
      <div class="card"><div class="card-body">
        <div class="metric-grid">
          <div class="metric"><div class="metric-label">Baseline Angle</div>
            <div class="metric-text" id="mAngleDesc">—</div><div class="metric-num" id="mAngleNum">—</div></div>
          <div class="metric"><div class="metric-label">Stroke Pressure</div>
            <div class="metric-text" id="mPressureDesc">—</div><div class="metric-num" id="mPressureNum">—</div></div>
          <div class="metric"><div class="metric-label">Letter Size</div>
            <div class="metric-text" id="mSizeDesc">—</div><div class="metric-num" id="mSizeNum">—</div></div>
          <div class="metric"><div class="metric-label">Stroke Density</div>
            <div class="metric-text" id="mDensityDesc">—</div><div class="metric-num" id="mDensityNum">—</div></div>
          <div class="metric"><div class="metric-label">Slant Angle</div>
            <div class="metric-text" id="mSlantDesc">—</div><div class="metric-num" id="mSlantNum">—</div></div>
          <div class="metric"><div class="metric-label">Stroke Points Analysed</div>
            <div class="metric-text" id="mStrokes">—</div></div>
        </div>
      </div></div>
    </div>

    <!-- Sentiment Fusion -->
    <div class="section">
      <div class="section-title">⚖️ Sentiment Fusion</div>
      <div class="grid-2">
        <div class="card"><div class="card-header">Score Breakdown</div>
          <div class="card-body">
            <div class="metric-grid" style="grid-template-columns:repeat(3,1fr);">
              <div class="metric"><div class="metric-label">Graphology</div>
                <div class="metric-text" id="gScore" style="font-size:1.3rem;font-family:'DM Mono',monospace;">-</div></div>
              <div class="metric"><div class="metric-label">Text NLP</div>
                <div class="metric-text" id="tScore" style="font-size:1.3rem;font-family:'DM Mono',monospace;">-</div></div>
              <div class="metric"><div class="metric-label">Combined</div>
                <div class="metric-text" id="cScore" style="font-size:1.3rem;font-family:'DM Mono',monospace;">-</div></div>
            </div>
            <div class="fusion-bar" id="fusionBar"></div>
            <div style="display:flex;justify-content:space-between;font-size:.88rem;color:var(--muted);">
              <span>📝 BiLSTM: <strong id="wGraph">60%</strong></span>
              <span>🤖 NLP: <strong id="wText">40%</strong></span>
            </div>
          </div>
        </div>
        <div class="card"><div class="card-header">Analysis Method</div>
          <div class="card-body">
            <p id="graphologyMethod" style="color:var(--muted);font-size:.9rem;">—</p>
            <div style="margin-top:1rem;font-size:.83rem;color:var(--muted);">
              <div>Feature Points: <span id="featurePoints">—</span></div>
              <div>Avg Pressure: <span id="avgPressure">—</span></div>
              <div>Avg Velocity: <span id="avgVelocity">—</span></div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Traits -->
    <div class="section">
      <div class="section-title">📝 Detailed Traits</div>
      <div class="grid-2">
        <div class="card"><div class="card-header">BiLSTM Graphological</div>
          <div class="card-body"><div class="traits" id="gTraits"></div></div></div>
        <div class="card"><div class="card-header">XLM-RoBERTa NLP</div>
          <div class="card-body"><div class="traits" id="tTraits"></div></div></div>
      </div>
    </div>

  </div><!-- /results -->
</div><!-- /container -->

<script>
/* ── State ── */
var currentMode        = 'invest';
var selectedFile       = null;
var currentKannadaText = '';
var currentEnglishText = '';
var currentSummaryEn   = '';
var currentSummaryKn   = '';
var activeAudio        = null;

/* ── Mode Toggle ── */
function setMode(mode) {
  currentMode = mode;
  document.getElementById('btnInvest').className = 'mode-btn invest' + (mode==='invest'?' active':'');
  document.getElementById('btnMental').className = 'mode-btn mental' + (mode==='mental'?' active':'');
  document.getElementById('panelInvest').className = 'forensic-panel' + (mode==='invest'?' active':'');
  document.getElementById('panelMental').className = 'forensic-panel' + (mode==='mental'?' active':'');
}

/* ── Upload ── */
var dropZone  = document.getElementById('dropZone');
var fileInput = document.getElementById('fileInput');
var analyzeBtn= document.getElementById('analyzeBtn');
dropZone.addEventListener('dragover',  function(e){e.preventDefault();dropZone.classList.add('dragover');});
dropZone.addEventListener('dragleave', function(){dropZone.classList.remove('dragover');});
dropZone.addEventListener('drop', function(e){
  e.preventDefault(); dropZone.classList.remove('dragover');
  if(e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
dropZone.addEventListener('click', function(){fileInput.click();});
fileInput.addEventListener('change', function(e){if(e.target.files[0]) handleFile(e.target.files[0]);});
function handleFile(file) {
  selectedFile = file;
  analyzeBtn.disabled = false;
  analyzeBtn.textContent = 'Analyze "' + file.name + '"';
}

/* ── Analyze ── */
async function analyze() {
  if (!selectedFile) return;
  document.getElementById('loadingOverlay').classList.add('active');
  try {
    var fd = new FormData();
    fd.append('image', selectedFile);
    var res  = await fetch('/analyze', {method:'POST', body:fd});
    var data = await res.json();
    if (data.error) throw new Error(data.error);
    displayResults(data);
  } catch(err) {
    alert('Error: ' + err.message);
  } finally {
    document.getElementById('loadingOverlay').classList.remove('active');
  }
}

/* ── Gauge SVG Builder ── */
function makeGauge(value, color, label, desc) {
  var r = 36, circ = 2*Math.PI*r;
  var offset = circ - (value/100)*circ;
  return '<div class="gauge-card">' +
    '<div class="gauge-label">' + label + '</div>' +
    '<div class="gauge-ring">' +
      '<svg width="90" height="90" viewBox="0 0 90 90">' +
        '<circle class="bg" cx="45" cy="45" r="' + r + '"/>' +
        '<circle class="fg" cx="45" cy="45" r="' + r + '" stroke="' + color + '" ' +
          'stroke-dasharray="' + circ + '" stroke-dashoffset="' + offset + '"/>' +
      '</svg>' +
      '<div class="gauge-num" style="color:' + color + '">' + value + '</div>' +
    '</div>' +
    '<div class="gauge-desc">' + desc + '</div>' +
  '</div>';
}

/* ── Render Flags ── */
function renderFlags(flags, containerId) {
  document.getElementById(containerId).innerHTML = flags.map(function(f){
    return '<div class="flag-item ' + f.severity + '">' +
      '<div class="flag-icon">' + f.icon + '</div>' +
      '<div style="flex:1">' +
        '<div class="flag-label">' + f.label + '</div>' +
        '<div class="flag-detail">' + f.detail + '</div>' +
      '</div>' +
      '<span class="flag-sev sev-' + f.severity + '">' + f.severity.toUpperCase() + '</span>' +
    '</div>';
  }).join('');
}

/* ── Display Results ── */
function displayResults(data) {
  document.getElementById('results').classList.add('active');
  currentKannadaText = data.kannada_text || '';
  currentEnglishText = data.english_text || '';
  currentSummaryEn   = data.personality_summary_en || '';
  currentSummaryKn   = data.personality_summary_kn || '';

  /* Sentiment Banner */
  var emojis = {POSITIVE:'😊', NEGATIVE:'😔', NEUTRAL:'😐'};
  var banner  = document.getElementById('sentimentBanner');
  banner.className = 'sentiment-banner ' + data.final_sentiment.toLowerCase();
  document.getElementById('sentimentEmoji').textContent = emojis[data.final_sentiment]||'😐';
  document.getElementById('sentimentLabel').textContent = data.final_sentiment;
  document.getElementById('sentimentScore').textContent = 'Combined Score: ' + data.combined_score;

  /* Personality Summary */
  document.getElementById('psSummaryEn').textContent = currentSummaryEn || '—';
  document.getElementById('psSummaryKn').textContent = currentSummaryKn || '—';
  document.getElementById('ttsEnBtn').style.display  = currentSummaryEn ? 'inline-flex':'none';
  document.getElementById('ttsKnBtn').style.display  = currentSummaryKn ? 'inline-flex':'none';
  stopAllAudio();

  /* ── Investigation Panel ── */
  var inv = data.forensic_investigation;
  var isc = document.getElementById('invStateCard');
  isc.style.borderColor = inv.state_color;
  isc.style.background  = inv.state_color + '18';
  isc.style.color        = inv.state_color;
  document.getElementById('invStateIcon').textContent  = inv.state_icon;
  document.getElementById('invStateLabel').textContent = inv.emotional_state;
  document.getElementById('invSummary').textContent    = inv.investigation_summary;
  document.getElementById('invGaugeGrid').innerHTML =
    makeGauge(inv.deception_risk,   '#6b4c9a', 'Deception Risk',    riskDesc(inv.deception_risk)) +
    makeGauge(inv.duress_level,     '#8b2635', 'Duress Level',      riskDesc(inv.duress_level)) +
    makeGauge(inv.aggression_index, '#c0392b', 'Aggression Index',  riskDesc(inv.aggression_index)) +
    makeGauge(inv.concealment_score,'#2c3e50', 'Concealment Score', riskDesc(inv.concealment_score));
  renderFlags(inv.forensic_flags, 'invFlags');

  /* ── Mental Health Panel ── */
  var mh = data.forensic_mental_health;
  var ub = document.getElementById('mhUrgencyBar');
  ub.style.borderColor = mh.urgency_color;
  ub.style.background  = mh.urgency_color + '18';
  ub.style.color        = mh.urgency_color;
  document.getElementById('mhUrgencyIcon').textContent = mh.urgency_icon;
  document.getElementById('mhUrgencyText').textContent = mh.urgency;
  document.getElementById('mhGaugeGrid').innerHTML =
    makeGauge(mh.depression_risk,  '#2c3e50', 'Depression Risk',  riskDesc(mh.depression_risk)) +
    makeGauge(mh.anxiety_level,    '#e8892a', 'Anxiety Level',    riskDesc(mh.anxiety_level)) +
    makeGauge(mh.trauma_markers,   '#8b2635', 'Trauma Markers',   riskDesc(mh.trauma_markers)) +
    makeGauge(mh.resilience_score, '#2d6a4f', 'Resilience Score', resilDesc(mh.resilience_score));
  renderFlags(mh.clinical_flags, 'mhFlags');
  document.getElementById('mhClinSummary').textContent = mh.clinical_summary;

  /* OCR */
  document.getElementById('kannadaText').textContent = currentKannadaText || '(no text detected)';
  document.getElementById('englishText').textContent = currentEnglishText || '(no translation)';
  document.getElementById('ocrMethod').textContent   = data.ocr_method || '—';
  var cb = document.getElementById('ocrConfidence');
  cb.textContent = data.ocr_confidence;
  cb.className   = 'confidence-badge conf-' + data.ocr_confidence;
  document.getElementById('ttsOcrBtn').style.display = currentKannadaText ? 'inline-flex':'none';
  document.getElementById('ttsEngBtn').style.display = currentEnglishText ? 'inline-flex':'none';

  /* Images */
  document.getElementById('imgOriginal').src = 'data:image/jpeg;base64,' + data.original_image;
  document.getElementById('imgSkeleton').src = 'data:image/jpeg;base64,' + data.skeleton_image;
  document.getElementById('imgBinary').src   = 'data:image/jpeg;base64,' + data.binary_image;
  document.getElementById('imgPressure').src = 'data:image/jpeg;base64,' + data.pressure_map;

  /* Narrative */
  document.getElementById('narrativeText').textContent = data.g_narrative || '—';

  /* Metrics */
  document.getElementById('mAngleDesc').textContent    = data.angle_desc    ||'—';
  document.getElementById('mAngleNum').textContent     = '('+data.angle+'°)';
  document.getElementById('mPressureDesc').textContent = data.pressure_desc ||'—';
  document.getElementById('mPressureNum').textContent  = '('+data.pressure+')';
  document.getElementById('mSizeDesc').textContent     = data.size_desc     ||'—';
  document.getElementById('mSizeNum').textContent      = '('+data.size+')';
  document.getElementById('mDensityDesc').textContent  = data.density_desc  ||'—';
  document.getElementById('mDensityNum').textContent   = '('+data.density+')';
  document.getElementById('mSlantDesc').textContent    = data.slant_desc    ||'—';
  document.getElementById('mSlantNum').textContent     = '('+data.slant+'°)';
  document.getElementById('mStrokes').textContent      = (data.feature_stats&&data.feature_stats.sequence_length)||'—';

  /* BiLSTM personality */
  if (data.bilstm_personality) {
    document.getElementById('personalitySection').style.display='block';
    var p     = data.bilstm_personality;
    var items = [
      {k:'emotional_stability',n:'Emotional Stability'},
      {k:'social_confidence',  n:'Social Confidence'},
      {k:'stress_level',       n:'Stress Level'},
      {k:'optimism',           n:'Optimism'},
      {k:'creativity',         n:'Creativity'},
      {k:'attention_to_detail',n:'Attention to Detail'},
      {k:'energy_level',       n:'Energy Level'},
      {k:'mood_stability',     n:'Mood Stability'}
    ];
    document.getElementById('personalityGrid').innerHTML = items.map(function(item){
      var val=p[item.k], cls=val>0.2?'positive':(val<-0.2?'negative':'');
      return '<div class="personality-item"><span class="personality-name">'+item.n+'</span>'+
        '<span class="personality-value '+cls+'">'+val.toFixed(2)+'</span></div>';
    }).join('');
  } else {
    document.getElementById('personalitySection').style.display='none';
  }

  /* Scores & fusion */
  document.getElementById('gScore').textContent = data.g_score;
  document.getElementById('tScore').textContent = data.t_score;
  document.getElementById('cScore').textContent = data.combined_score;
  var wg = data.fusion_weights.graphology, wt = data.fusion_weights.text;
  document.getElementById('fusionBar').innerHTML =
    '<div class="fusion-segment graphology" style="width:'+(wg*100)+'%"></div>'+
    '<div class="fusion-segment text" style="width:'+(wt*100)+'%"></div>';
  document.getElementById('wGraph').textContent = (wg*100).toFixed(0)+'%';
  document.getElementById('wText').textContent  = (wt*100).toFixed(0)+'%';
  document.getElementById('graphologyMethod').textContent = data.graphology_method||'—';
  document.getElementById('featurePoints').textContent    = (data.feature_stats&&data.feature_stats.sequence_length)||'N/A';
  document.getElementById('avgPressure').textContent      = (data.feature_stats&&data.feature_stats.avg_pressure)||'N/A';
  document.getElementById('avgVelocity').textContent      = (data.feature_stats&&data.feature_stats.avg_velocity)||'N/A';

  /* Traits */
  document.getElementById('gTraits').innerHTML = (data.g_traits||[]).map(function(t){
    return '<span class="trait bilstm">'+t+'</span>';}).join('');
  document.getElementById('tTraits').innerHTML = (data.t_traits||[]).map(function(t){
    return '<span class="trait ai">'+t+'</span>';}).join('');

  document.getElementById('results').scrollIntoView({behavior:'smooth'});
}

function riskDesc(v) {
  if(v>=70) return 'High';
  if(v>=40) return 'Moderate';
  if(v>=20) return 'Low';
  return 'Minimal';
}
function resilDesc(v) {
  if(v>=70) return 'Strong';
  if(v>=50) return 'Moderate';
  return 'Low';
}

/* ══════════ TTS ══════════ */
function stopAllAudio() {
  if(activeAudio){activeAudio.pause();activeAudio=null;}
  ['ttsSummaryPlayer','ttsOcrPlayer','ttsEngPlayer'].forEach(function(id){
    var el=document.getElementById(id); el.src=''; el.style.display='none';
  });
  window.speechSynthesis&&window.speechSynthesis.cancel();
  resetBtn('ttsEnBtn','ttsEnLabel','🔊 Listen in English');
  resetBtn('ttsKnBtn','ttsKnLabel','🔊 ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ');
  resetBtn('ttsOcrBtn','ttsOcrLabel','🔊 Listen');
  resetBtn('ttsEngBtn','ttsEngLabel','🔊 Listen');
}
function resetBtn(btnId,labelId,defaultText){
  var btn=document.getElementById(btnId);
  if(!btn)return;
  btn.classList.remove('loading','playing');
  document.getElementById(labelId).textContent=defaultText;
}

async function ttsPlay(text, lang, btnId, labelId, playerId, defaultLabel) {
  if(!text)return;
  var btn=document.getElementById(btnId);
  if(btn.classList.contains('playing')){stopAllAudio();return;}
  stopAllAudio();
  btn.classList.add('loading');
  document.getElementById(labelId).textContent='Loading…';

  /* Strategy 1 — Web Speech API */
  if('speechSynthesis' in window){
    var voices=window.speechSynthesis.getVoices();
    var pfx=lang==='kn'?'kn':'en';
    var voice=voices.find(function(v){return v.lang.toLowerCase().startsWith(pfx);});
    if(voice||(lang==='en')){
      var utt=new SpeechSynthesisUtterance(text);
      if(voice) utt.voice=voice;
      utt.lang=lang==='kn'?'kn-IN':'en-US';
      utt.rate=lang==='kn'?0.85:1.0;
      utt.onstart=function(){btn.classList.remove('loading');btn.classList.add('playing');
        document.getElementById(labelId).textContent='⏹ Stop';};
      utt.onend=utt.onerror=function(){resetBtn(btnId,labelId,defaultLabel);};
      window.speechSynthesis.speak(utt);
      return;
    }
  }

  /* Strategy 2 — server gTTS (sends lang param) */
  try {
    var res=await fetch('/tts',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:text, lang:lang})});
    if(!res.ok){var e=await res.json();throw new Error(e.error||'TTS failed');}
    var blob=await res.blob();
    var url=URL.createObjectURL(blob);
    var player=document.getElementById(playerId);
    player.src=url; player.style.display='block';
    await player.play();
    btn.classList.remove('loading');btn.classList.add('playing');
    document.getElementById(labelId).textContent='⏹ Stop';
    player.onended=function(){resetBtn(btnId,labelId,defaultLabel);URL.revokeObjectURL(url);};
    activeAudio=player;
  } catch(err){
    btn.classList.remove('loading');
    resetBtn(btnId,labelId,'⚠ TTS failed');
    console.error('TTS error:',err.message);
  }
}

function speakSummary(lang){
  if(lang==='kn') ttsPlay(currentSummaryKn,'kn','ttsKnBtn','ttsKnLabel','ttsSummaryPlayer','🔊 ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ');
  else            ttsPlay(currentSummaryEn,'en','ttsEnBtn','ttsEnLabel','ttsSummaryPlayer','🔊 Listen in English');
}
function speakOcr()     { ttsPlay(currentKannadaText,'kn','ttsOcrBtn','ttsOcrLabel','ttsOcrPlayer','🔊 Listen'); }
function speakEnglish() { ttsPlay(currentEnglishText,'en','ttsEngBtn','ttsEngLabel','ttsEngPlayer','🔊 Listen'); }

if('speechSynthesis' in window){
  window.speechSynthesis.getVoices();
  window.speechSynthesis.onvoiceschanged=function(){window.speechSynthesis.getVoices();};
}
</script>
</body>
</html>"""


# ── Fix the walrus operator issue in analyze_image ────────────
def analyze_image(img_path, image_data=None, mime_type=None):
    print(f"\n{'='*50}\nAnalyzing: {os.path.basename(img_path)}\n{'='*50}")
    g_result   = graphology_analyzer.analyze(img_path)
    ocr_result = ocr_translator.extract_text(img_path, image_data, mime_type)
    if ocr_result['kannada_text'] and not ocr_result['english_text']:
        ocr_result['english_text'] = ocr_translator.translate(ocr_result['kannada_text'])
    combined_text = f"{ocr_result['kannada_text']} {ocr_result['english_text']}".strip()
    t_score, t_traits, text_sentiment = sentiment_analyzer.predict(combined_text)
    conf_map = {'high':1.0,'medium':0.6,'low':0.3}
    twf = conf_map.get(ocr_result['confidence'], 0.3)
    if not ocr_result['kannada_text'].strip():
        twf = 0.0
    wg = 0.6 + (0.4*(1-twf))
    wt = 0.4 * twf
    total = wg + wt
    wg /= total; wt /= total
    combined_score  = round((g_result['g_score']*wg) + (t_score*wt), 2)
    if ocr_result['confidence'] == 'high' and text_sentiment != 'NEUTRAL':
        final_sentiment = text_sentiment
    else:
        final_sentiment = ('POSITIVE' if combined_score >= 0.5
                           else 'NEGATIVE' if combined_score <= -0.5 else 'NEUTRAL')
    personality_en, personality_kn = build_personality_summary(
        g_result['angle'], g_result['pressure'], g_result['size'],
        g_result['density'], g_result['slant'], final_sentiment,
        g_result.get('bilstm_personality')
    )
    forensic_investigation = compute_forensic_investigation(
        g_result['angle'], g_result['pressure'], g_result['size'],
        g_result['density'], g_result['slant'],
        g_result.get('bilstm_personality'), g_result['g_score'],
        text_sentiment, combined_text
    )
    forensic_mental_health = compute_forensic_mental_health(
        g_result['angle'], g_result['pressure'], g_result['size'],
        g_result['density'], g_result['slant'],
        g_result.get('bilstm_personality'), g_result['g_score'],
        text_sentiment, combined_text
    )
    return {
        'kannada_text':   ocr_result['kannada_text'],
        'english_text':   ocr_result['english_text'],
        'ocr_confidence': ocr_result['confidence'],
        'ocr_method':     ocr_result['ocr_method'],
        'ocr_notes':      ocr_result.get('notes',''),
        'angle':          g_result['angle'],
        'pressure':       g_result['pressure'],
        'size':           g_result['size'],
        'density':        g_result['density'],
        'slant':          g_result['slant'],
        'angle_desc':     g_result['angle_desc'],
        'pressure_desc':  g_result['pressure_desc'],
        'size_desc':      g_result['size_desc'],
        'density_desc':   g_result['density_desc'],
        'slant_desc':     g_result['slant_desc'],
        'g_narrative':    g_result['g_narrative'],
        'personality_summary_en': personality_en,
        'personality_summary_kn': personality_kn,
        'g_score':            g_result['g_score'],
        'g_traits':           g_result['g_traits'],
        'graphology_method':  g_result['method'],
        'bilstm_personality': g_result['bilstm_personality'],
        'feature_stats':      g_result['feature_stats'],
        't_score':         t_score,
        't_traits':        t_traits,
        'text_sentiment':  text_sentiment,
        'combined_score':  combined_score,
        'final_sentiment': final_sentiment,
        'fusion_weights':  {'graphology':round(wg,2),'text':round(wt,2)},
        'forensic_investigation': forensic_investigation,
        'forensic_mental_health': forensic_mental_health,
        'original_image': img_to_b64(img_path),
        'skeleton_image': encode_img(normalize_img(g_result['skeleton'])),
        'binary_image':   encode_img(g_result['binary']),
        'pressure_map':   encode_img(normalize_img(g_result['pressure_map']))
    }


# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return HTML_TEMPLATE

@app.route('/analyze', methods=['POST'])
def analyze_upload():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        file = request.files['image']
        if not file or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid or missing file'}), 400
        file.save(TEMP_PATH)
        image_data = open(TEMP_PATH, 'rb').read()
        mime_type  = get_mime_type(file.filename)
        result     = analyze_image(TEMP_PATH, image_data, mime_type)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/status')
def status():
    return jsonify({
        'easyocr_available':      EASYOCR_AVAILABLE,
        'transformers_available': TRANSFORMERS_AVAILABLE,
        'translator_available':   TRANSLATOR_AVAILABLE,
        'kannada_reader_loaded':  kannada_reader is not None
    })

if __name__ == '__main__':
    print("=" * 60)
    print("  ForensicScript — Handwriting Intelligence")
    print("=" * 60)
    print(f"  Modes : Criminal Investigation + Mental Health Screening")
    print(f"  OCR   : {'EasyOCR + Groq' if EASYOCR_AVAILABLE else 'Groq Vision only'}")
    print(f"  TTS   : English + Kannada (Web Speech + gTTS fallback)")
    print(f"  Temp  : {TEMP_PATH}")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)