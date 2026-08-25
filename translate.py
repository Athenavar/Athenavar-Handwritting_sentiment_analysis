import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'  # Force UTF-8 everywhere
os.chdir(r'D:\kannada_app')

from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
import pytesseract
from deep_translator import GoogleTranslator
import re
import time
import traceback
import easyocr
import json

app = Flask(__name__, template_folder=r'D:\kannada_app\templates')
app.config['JSON_AS_ASCII'] = False  # Allow Unicode in JSON responses
pytesseract.pytesseract.tesseract_cmd = r'D:\terr\tesseract.exe'

CLEANED_DIR = r'D:\kannada_cleaned'
IMG_PATH    = os.path.join(CLEANED_DIR, 'images')
LBL_PATH    = os.path.join(CLEANED_DIR, 'labels')


# ── EasyOCR Reader (loaded once globally) ────────────────────
_ocr_reader = None

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        print("[OCR] Loading EasyOCR model (first time only)...")
        _ocr_reader = easyocr.Reader(['kn', 'en'], gpu=False)
        print("[OCR] Model loaded.")
    return _ocr_reader


# ── OCR ───────────────────────────────────────────────────────
def run_ocr(image_path):
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 'OCR Error: Could not read image file'

        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        kernel_sharp = np.array([[0, -1,  0],
                                  [-1,  5, -1],
                                  [0, -1,  0]])
        img = cv2.filter2D(img, -1, kernel_sharp)

        _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = np.ones((2, 2), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        temp_proc = r'D:\kannada_app\temp_processed.jpg'
        cv2.imwrite(temp_proc, thresh)

        reader  = get_ocr_reader()
        results = reader.readtext(temp_proc, detail=1, paragraph=False)

        print(f"[OCR] EasyOCR raw results: {results}")

        lines = []
        for (bbox, text, confidence) in results:
            print(f"[OCR]   text={text!r}  confidence={confidence:.2f}")
            if confidence > 0.30 and text.strip():
                lines.append(text.strip())

        final_text = ' '.join(lines).strip()
        print(f"[OCR] Final text: {final_text!r}")

        return final_text or 'Could not recognize text'

    except Exception as e:
        traceback.print_exc()
        return f'OCR Error: {str(e)}'


# ── Translation ───────────────────────────────────────────────
def clean_kannada_text(text):
    cleaned = re.sub(r'[^\u0C80-\u0CFF\s]', '', text)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def translate(kannada_text, retries=3, delay=1.5):
    if not kannada_text or kannada_text in ('Unknown', 'Could not recognize text', 'N/A'):
        return 'N/A', 'skipped'

    cleaned = clean_kannada_text(kannada_text)
    if not cleaned:
        return 'N/A (no valid Kannada characters found)', 'skipped'

    for attempt in range(retries):
        try:
            result = GoogleTranslator(source='kn', target='en').translate(cleaned)
            if result and result.strip():
                return result.strip(), 'GoogleTranslator'
        except Exception as e:
            print(f"[Translation] Attempt {attempt + 1} failed: {e}")
            time.sleep(delay)

    try:
        result = GoogleTranslator(source='auto', target='en').translate(kannada_text)
        if result and result.strip():
            return result.strip(), 'GoogleTranslator (auto-detect fallback)'
    except Exception as e:
        print(f"[Translation] Fallback also failed: {e}")

    return 'Translation unavailable', 'failed'


# ── Text Sentiment ────────────────────────────────────────────
POSITIVE_WORDS = [
    'ಸಂತೋಷ', 'ಸಂತೋಷವಾಗಿ', 'ಪ್ರೀತಿ', 'ಒಳ್ಳೆಯ', 'ಸುಂದರ', 'ಆನಂದ',
    'ಶ್ರೇಷ್ಠ', 'ಉತ್ತಮ', 'ಯಶಸ್ಸು', 'ಧೈರ್ಯ', 'ಸ್ನೇಹ', 'ನಗು', 'ಇಷ್ಟ',
    'ಇಷ್ಟಪಡುತ್ತೇನೆ', 'ಚೆನ್ನಾಗಿದೆ', 'ಪ್ರೀತಿಸುತ್ತೇನೆ', 'ಸಂತೋಷವಾಗಿದ್ದೇನೆ',
    'happy', 'joy', 'love', 'good', 'great', 'excellent', 'success',
    'wonderful', 'beautiful', 'amazing', 'positive', 'smile', 'peace',
    'like', 'enjoy', 'pleased', 'glad', 'cheerful'
]
NEGATIVE_WORDS = [
    'ದುಃಖ', 'ಅಳು', 'ಕೋಪ', 'ಭಯ', 'ನೋವು', 'ಕಷ್ಟ', 'ಚಿಂತೆ',
    'ಹತಾಶ', 'ಸೋಲು', 'ಕೆಟ್ಟ', 'ನಿರಾಶೆ', 'ಅಪಾಯ', 'ಬೇಜಾರು',
    'sad', 'cry', 'anger', 'fear', 'pain', 'bad', 'hate',
    'terrible', 'horrible', 'negative', 'failure', 'stress', 'worry',
    'dislike', 'unhappy', 'depressed', 'anxious'
]

def text_sentiment(kannada_text, english_text):
    score    = 0
    traits   = []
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
        kernel      = np.ones((2, 2), np.uint8)
        self.thresh = cv2.morphologyEx(self.thresh, cv2.MORPH_OPEN, kernel)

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
        line = cv2.fitLine(coords, cv2.DIST_L2, 0, 0.01, 0.01)
        vx = float(line[0].flat[0])
        vy = float(line[1].flat[0])
        return round(float(np.degrees(np.arctan2(vy, vx))), 2)

    def graphology_sentiment(self, angle, pressure, size, density):
        score  = 0
        traits = []
        # NOTE: Using plain ASCII -> instead of Unicode arrow to avoid encoding issues
        if angle > 2.0:
            score += 1;   traits.append("Rising Baseline -> Optimistic")
        elif angle < -2.0:
            score -= 1;   traits.append("Falling Baseline -> Pessimistic")
        if pressure > 200:
            score -= 0.5; traits.append("Heavy Pressure -> Stressed")
        elif pressure < 150:
            score += 0.5; traits.append("Light Pressure -> Calm")
        if size > 30:
            score += 0.5; traits.append("Large Letters -> Confident")
        elif size < 10:
            score -= 0.5; traits.append("Small Letters -> Anxious")
        if density > 0.3:
            score -= 0.5; traits.append("High Density -> Tense")
        elif density < 0.1:
            score += 0.5; traits.append("Low Density -> Relaxed")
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


# ── Helpers ───────────────────────────────────────────────────
def img_to_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def thresh_to_b64(thresh):
    _, buf = cv2.imencode('.jpg', thresh)
    return base64.b64encode(buf).decode('utf-8')

def safe_jsonify(data):
    """Safely serialize to JSON — handles all Unicode including Kannada."""
    response = app.response_class(
        response=json.dumps(data, ensure_ascii=False),
        status=200,
        mimetype='application/json; charset=utf-8'
    )
    return response


# ── Core Response Builder ─────────────────────────────────────
def build_response(img_path, kannada_word=None, use_ocr=False):
    print(f"[DEBUG] build_response called with: {img_path}")
    print(f"[DEBUG] File exists: {os.path.exists(img_path)}")

    analyzer = HandwritingAnalyzer(img_path)
    analyzer.preprocess()
    features = analyzer.analyze()
    print(f"[DEBUG] Features: {features}")

    if kannada_word:
        ocr_text   = kannada_word
        ocr_source = 'Dataset Label'
    elif use_ocr:
        ocr_text   = run_ocr(img_path)
        ocr_source = 'OCR'
    else:
        ocr_text   = 'Unknown'
        ocr_source = 'Unknown'

    print(f"[DEBUG] OCR text: {ocr_text}")

    if ocr_text not in ('Unknown', 'Could not recognize text'):
        english_text, translation_method = translate(ocr_text)
    else:
        english_text, translation_method = 'N/A', 'skipped'

    print(f"[DEBUG] Kannada : {ocr_text}")
    print(f"[DEBUG] English : {english_text}  (via {translation_method})")

    t_score, t_traits = text_sentiment(ocr_text, english_text)
    combined_score    = round((features['g_score'] * 0.6) + (t_score * 0.4), 2)

    if combined_score >= 0.5:
        sentiment = 'POSITIVE'
    elif combined_score <= -0.5:
        sentiment = 'NEGATIVE'
    else:
        sentiment = 'NEUTRAL'

    return {
        'kannada_text'      : ocr_text,
        'english_text'      : english_text,
        'translation_method': translation_method,
        'ocr_source'        : ocr_source,
        'angle'             : features['angle'],
        'pressure'          : features['pressure'],
        'size'              : features['size'],
        'density'           : features['density'],
        'slant'             : features['slant'],
        'g_score'           : features['g_score'],
        't_score'           : t_score,
        'combined_score'    : combined_score,
        'sentiment'         : sentiment,
        'g_traits'          : features['g_traits'],
        't_traits'          : t_traits,
        'original_image'    : img_to_b64(img_path),
        'processed_image'   : thresh_to_b64(analyzer.thresh)
    }


# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index_kann.html')

@app.route('/analyze_upload', methods=['POST'])
def analyze_upload():
    if 'file' not in request.files or request.files['file'].filename == '':
        return jsonify({'error': 'No file uploaded'}), 400
    os.makedirs(r'D:\kannada_app', exist_ok=True)
    temp_path = r'D:\kannada_app\temp_upload.jpg'
    request.files['file'].save(temp_path)
    print(f"[DEBUG] Saved upload to: {temp_path}")
    try:
        result = build_response(temp_path, use_ocr=True)
        return safe_jsonify(result)   # ← uses safe_jsonify instead of jsonify
    except Exception as e:
        print("[ERROR] Exception in analyze_upload:")
        traceback.print_exc()
        return safe_jsonify({'error': str(e)})

@app.route('/analyze_filename', methods=['POST'])
def analyze_filename():
    filename = request.get_json().get('filename', '').strip()
    if not filename.endswith('.jpg'):
        filename += '.jpg'
    img_full = os.path.join(IMG_PATH, filename)
    if not os.path.exists(img_full):
        return safe_jsonify({'error': f'Image not found: {filename}'})
    stem     = os.path.splitext(filename)[0]
    lbl_full = os.path.join(LBL_PATH, stem + '.txt')
    kannada_word = None
    if os.path.exists(lbl_full):
        with open(lbl_full, 'r', encoding='utf-8') as f:
            kannada_word = f.read().strip()
    try:
        return safe_jsonify(build_response(img_full, kannada_word=kannada_word))
    except Exception as e:
        print("[ERROR] Exception in analyze_filename:")
        traceback.print_exc()
        return safe_jsonify({'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)