from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os
import base64
import pytesseract
from deep_translator import GoogleTranslator

app = Flask(__name__)
pytesseract.pytesseract.tesseract_cmd = r'D:\pytesseract\tesseract.exe'

CLEANED_DIR = r'D:\kannada_cleaned'
IMG_PATH    = os.path.join(CLEANED_DIR, 'images')
LBL_PATH    = os.path.join(CLEANED_DIR, 'labels')

# ── OCR ───────────────────────────────────────────────────────
def run_ocr(image_path):
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Try sentence mode first (psm 6), fallback to word mode (psm 8)
        text = pytesseract.image_to_string(thresh, lang='kan', config='--psm 6')
        if not text.strip():
            text = pytesseract.image_to_string(thresh, lang='kan', config='--psm 8')
        return text.strip() or 'Could not recognize text'
    except Exception as e:
        return f'OCR Error: {str(e)}'

# ── Translation ───────────────────────────────────────────────
def translate(kannada_text):
    try:
        return GoogleTranslator(source='kn', target='en').translate(kannada_text) or 'N/A'
    except:
        return 'Translation unavailable'

# ── Text Sentiment ────────────────────────────────────────────
POSITIVE_WORDS = [
    'ಸಂತೋಷ','ಸಂತೋಷವಾಗಿ','ಪ್ರೀತಿ','ಒಳ್ಳೆಯ','ಸುಂದರ','ಆನಂದ',
    'ಶ್ರೇಷ್ಠ','ಉತ್ತಮ','ಯಶಸ್ಸು','ಧೈರ್ಯ','ಸ್ನೇಹ','ನಗು',
    'happy','joy','love','good','great','excellent','success',
    'wonderful','beautiful','amazing','positive','smile','peace'
]
NEGATIVE_WORDS = [
    'ದುಃಖ','ಅಳು','ಕೋಪ','ಭಯ','ನೋವು','ಕಷ್ಟ','ಚಿಂತೆ',
    'ಹತಾಶ','ಸೋಲು','ಕೆಟ್ಟ','ನಿರಾಶೆ','ಅಪಾಯ',
    'sad','cry','anger','fear','pain','bad','hate',
    'terrible','horrible','negative','failure','stress','worry'
]

def text_sentiment(kannada_text, english_text):
    score  = 0
    traits = []
    combined = (kannada_text + ' ' + english_text).lower()

    for word in POSITIVE_WORDS:
        if word.lower() in combined:
            score += 1
            traits.append(f'Positive word: "{word}"')

    for word in NEGATIVE_WORDS:
        if word.lower() in combined:
            score -= 1
            traits.append(f'Negative word: "{word}"')

    return round(score, 2), traits

# ── Graphology Analyzer ───────────────────────────────────────
class HandwritingAnalyzer:
    def __init__(self, image_path):
        self.image_path = image_path
        self.image      = cv2.imread(image_path)
        self.gray       = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.thresh     = None

    def preprocess(self):
        _, self.thresh = cv2.threshold(
            self.gray, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        self.thresh = cv2.medianBlur(self.thresh, 3)

    def get_baseline_angle(self):
        coords = np.column_stack(np.where(self.thresh > 0))
        if len(coords) < 5:
            return 0.0
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        return round(float(angle), 2)

    def get_pressure(self):
        px = self.thresh[self.thresh > 0]
        return round(float(np.mean(px)), 2) if len(px) > 0 else 0.0

    def get_letter_size(self):
        contours, _ = cv2.findContours(
            self.thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        heights = [cv2.boundingRect(c)[3] for c in contours if cv2.contourArea(c) > 10]
        return round(float(np.mean(heights)), 2) if heights else 0.0

    def get_stroke_density(self):
        return round(np.count_nonzero(self.thresh) / self.thresh.size, 4)

    def get_slant(self):
        coords = np.column_stack(np.where(self.thresh > 0))
        if len(coords) < 5:
            return 0.0
        [vx, vy, _, _] = cv2.fitLine(coords, cv2.DIST_L2, 0, 0.01, 0.01)
        return round(float(np.degrees(np.arctan2(float(vy), float(vx)))), 2)

    def graphology_sentiment(self, angle, pressure, size, density):
        score  = 0
        traits = []

        if angle > 2.0:
            score += 1
            traits.append("Rising Baseline → Optimistic")
        elif angle < -2.0:
            score -= 1
            traits.append("Falling Baseline → Pessimistic")

        if pressure > 200:
            score -= 0.5
            traits.append("Heavy Pressure → Stressed")
        elif pressure < 150:
            score += 0.5
            traits.append("Light Pressure → Calm")

        if size > 30:
            score += 0.5
            traits.append("Large Letters → Confident")
        elif size < 10:
            score -= 0.5
            traits.append("Small Letters → Anxious")

        if density > 0.3:
            score -= 0.5
            traits.append("High Density → Tense")
        elif density < 0.1:
            score += 0.5
            traits.append("Low Density → Relaxed")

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
            'angle'   : angle,
            'pressure': pressure,
            'size'    : size,
            'density' : density,
            'slant'   : slant,
            'g_score' : g_score,
            'g_traits': g_traits
        }

def img_to_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def thresh_to_b64(thresh):
    _, buf = cv2.imencode('.jpg', thresh)
    return base64.b64encode(buf).decode('utf-8')

def build_response(img_path, kannada_word=None, use_ocr=False):
    # Graphology
    analyzer = HandwritingAnalyzer(img_path)
    analyzer.preprocess()
    features = analyzer.analyze()

    # OCR or use label
    if kannada_word:
        ocr_text = kannada_word
        ocr_source = 'Dataset Label'
    elif use_ocr:
        ocr_text   = run_ocr(img_path)
        ocr_source = 'OCR'
    else:
        ocr_text   = 'Unknown'
        ocr_source = 'Unknown'

    # Translation
    english_text = translate(ocr_text) if ocr_text not in ('Unknown', 'Could not recognize text') else 'N/A'

    # Text sentiment
    t_score, t_traits = text_sentiment(ocr_text, english_text)

    # Combined score (graphology 60% + text 40%)
    combined_score = round((features['g_score'] * 0.6) + (t_score * 0.4), 2)

    if combined_score >= 0.5:
        sentiment = 'POSITIVE'
    elif combined_score <= -0.5:
        sentiment = 'NEGATIVE'
    else:
        sentiment = 'NEUTRAL'

    return {
        'kannada_text'    : ocr_text,
        'english_text'    : english_text,
        'ocr_source'      : ocr_source,
        'angle'           : features['angle'],
        'pressure'        : features['pressure'],
        'size'            : features['size'],
        'density'         : features['density'],
        'slant'           : features['slant'],
        'g_score'         : features['g_score'],
        't_score'         : t_score,
        'combined_score'  : combined_score,
        'sentiment'       : sentiment,
        'g_traits'        : features['g_traits'],
        't_traits'        : t_traits,
        'original_image'  : img_to_b64(img_path),
        'processed_image' : thresh_to_b64(analyzer.thresh)
    }


# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze_upload', methods=['POST'])
def analyze_upload():
    if 'file' not in request.files or request.files['file'].filename == '':
        return jsonify({'error': 'No file uploaded'}), 400
    os.makedirs(r'D:\kannada_app', exist_ok=True)
    temp_path = r'D:\kannada_app\temp_upload.jpg'
    request.files['file'].save(temp_path)
    try:
        return jsonify(build_response(temp_path, use_ocr=True))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analyze_filename', methods=['POST'])
def analyze_filename():
    filename = request.get_json().get('filename', '').strip()
    if not filename.endswith('.jpg'):
        filename += '.jpg'
    img_full = os.path.join(IMG_PATH, filename)
    if not os.path.exists(img_full):
        return jsonify({'error': f'Image not found: {filename}'}), 404
    stem     = os.path.splitext(filename)[0]
    lbl_full = os.path.join(LBL_PATH, stem + '.txt')
    kannada_word = None
    if os.path.exists(lbl_full):
        with open(lbl_full, 'r', encoding='utf-8') as f:
            kannada_word = f.read().strip()
    try:
        return jsonify(build_response(img_full, kannada_word=kannada_word))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    os.makedirs(r'D:\kannada_app\templates', exist_ok=True)
    app.run(debug=True, port=5000)