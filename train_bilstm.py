import os
import sys
import json
import base64
import cv2
import numpy as np
import traceback
import re
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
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

# ── Configuration ────────────────────────────────────────────
sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'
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

# Initialize EasyOCR if available
kannada_reader = None
if EASYOCR_AVAILABLE:
    try:
        print("[INFO] Loading EasyOCR for Kannada...")
        kannada_reader = easyocr.Reader(['kn', 'en'], gpu=False)
        print("[INFO] EasyOCR loaded successfully")
    except Exception as e:
        print(f"[WARNING] EasyOCR init failed: {e}")

# ── Enhanced BiLSTM Graphology Analyzer ──────────────────────
class EnhancedBiLSTMGraphology:
    """
    Advanced BiLSTM-style graphology with 12-dimensional feature analysis
    """
    def __init__(self):
        self.sequence_length = 100
        self.feature_dim = 12  # Extended features
        
    def extract_comprehensive_features(self, image_path):
        """
        Extract 12-dimensional stroke features for BiLSTM processing:
        1. Normalized X position
        2. Normalized Y position  
        3. Pen pressure (from pixel intensity)
        4. Stroke velocity
        5. Acceleration
        6. Curvature/Angle change
        7. Local density
        8. Slant angle
        9. Stroke width variation
        10. Temporal progress
        11. Baseline deviation
        12. Loop complexity
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        # Multi-scale preprocessing
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        
        # Adaptive thresholding for binary image
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Distance transform for pressure estimation
        dist_transform = cv2.distanceTransform(cv2.bitwise_not(binary), cv2.DIST_L2, 5)
        
        # Skeletonization
        skeleton = self._zhang_suen_thinning(binary)
        
        # Extract stroke contours for width analysis
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Trace strokes and extract features
        strokes = self._advanced_stroke_tracing(skeleton, dist_transform)
        
        # Convert to feature matrix
        features = self._compute_stroke_features(strokes, dist_transform, binary)
        
        # Pad/truncate to sequence length
        if len(features) < self.sequence_length:
            padding = np.zeros((self.sequence_length - len(features), self.feature_dim))
            features = np.vstack([features, padding]) if len(features) > 0 else padding
        else:
            # Sample evenly
            indices = np.linspace(0, len(features)-1, self.sequence_length, dtype=int)
            features = features[indices]
        
        return features, skeleton, binary, dist_transform
    
    def _zhang_suen_thinning(self, img):
        """Zhang-Suen parallel thinning algorithm"""
        size = np.size(img)
        skel = np.zeros(img.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        
        temp = img.copy()
        while True:
            eroded = cv2.erode(temp, element)
            dilated = cv2.dilate(eroded, element)
            temp_skel = cv2.subtract(temp, dilated)
            skel = cv2.bitwise_or(skel, temp_skel)
            temp = eroded.copy()
            if cv2.countNonZero(temp) == 0:
                break
        return skel
    
    def _advanced_stroke_tracing(self, skeleton, pressure_map):
        """Trace strokes with pressure information"""
        y_coords, x_coords = np.where(skeleton > 0)
        if len(y_coords) == 0:
            return []
        
        points = [(int(x), int(y), float(pressure_map[y, x])) for x, y in zip(x_coords, y_coords)]
        
        # Sort by x (writing direction) with y as secondary
        points.sort(key=lambda p: (p[0], p[1]))
        
        # Cluster into strokes using DBSCAN-like approach
        strokes = []
        current_stroke = [points[0]]
        max_gap = 15
        
        for i in range(1, len(points)):
            prev = current_stroke[-1]
            curr = points[i]
            distance = np.sqrt((curr[0] - prev[0])**2 + (curr[1] - prev[1])**2)
            
            if distance < max_gap:
                current_stroke.append(curr)
            else:
                if len(current_stroke) >= 5:
                    strokes.append(current_stroke)
                current_stroke = [curr]
        
        if len(current_stroke) >= 5:
            strokes.append(current_stroke)
        
        return strokes
    
    def _compute_stroke_features(self, strokes, pressure_map, binary):
        """Compute 12-dimensional feature vector for each point"""
        all_features = []
        
        # Compute global baseline (average y of all points)
        all_y = [p[1] for stroke in strokes for p in stroke]
        baseline_y = np.mean(all_y) if all_y else 0
        
        for stroke_idx, stroke in enumerate(strokes):
            stroke_features = []
            
            for i, (x, y, pressure) in enumerate(stroke):
                feat = np.zeros(self.feature_dim)
                
                # 1. Normalized X (0-1)
                feat[0] = x / binary.shape[1] if binary.shape[1] > 0 else 0
                
                # 2. Normalized Y (0-1)
                feat[1] = y / binary.shape[0] if binary.shape[0] > 0 else 0
                
                # 3. Pen pressure (normalized)
                feat[2] = min(pressure / 10.0, 1.0)
                
                # 4. Velocity (distance from prev)
                if i > 0:
                    prev_x, prev_y, _ = stroke[i-1]
                    dist = np.sqrt((x - prev_x)**2 + (y - prev_y)**2)
                    feat[3] = min(dist / 20.0, 1.0)
                    
                    # 5. Acceleration (change in velocity)
                    if i > 1:
                        prev_prev_x, prev_prev_y, _ = stroke[i-2]
                        prev_dist = np.sqrt((prev_x - prev_prev_x)**2 + (prev_y - prev_prev_y)**2)
                        feat[4] = (dist - prev_dist) / 10.0
                    
                    # 6. Curvature (angle change)
                    if i > 0 and i < len(stroke) - 1:
                        next_x, next_y, _ = stroke[i+1]
                        v1 = np.array([x - prev_x, y - prev_y])
                        v2 = np.array([next_x - x, next_y - y])
                        v1_norm = np.linalg.norm(v1)
                        v2_norm = np.linalg.norm(v2)
                        if v1_norm > 0 and v2_norm > 0:
                            cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
                            angle = np.arccos(np.clip(cos_angle, -1, 1))
                            feat[5] = angle / np.pi
                
                # 7. Local density (neighborhood count)
                neighborhood = 10
                count = sum(1 for (px, py, _) in stroke 
                          if abs(px - x) < neighborhood and abs(py - y) < neighborhood)
                feat[6] = min(count / 20.0, 1.0)
                
                # 8. Slant angle (from vertical)
                if i > 0:
                    prev_x, prev_y, _ = stroke[i-1]
                    dx = x - prev_x
                    dy = y - prev_y
                    if dx != 0:
                        feat[7] = np.arctan(dx / abs(dy)) / (np.pi/2) if dy != 0 else 0
                
                # 9. Stroke width variation (local pressure variance)
                local_pressures = [p[2] for p in stroke[max(0,i-3):min(len(stroke),i+3)]]
                feat[8] = np.std(local_pressures) / 5.0 if len(local_pressures) > 1 else 0
                
                # 10. Temporal progress (0-1 within stroke)
                feat[9] = i / len(stroke) if len(stroke) > 1 else 0
                
                # 11. Baseline deviation (how far from average baseline)
                feat[10] = (y - baseline_y) / binary.shape[0] if binary.shape[0] > 0 else 0
                
                # 12. Loop complexity (detect loops/curves)
                if i > 2 and i < len(stroke) - 2:
                    # Check for direction changes
                    dirs = []
                    for j in range(i-2, i+2):
                        dx = stroke[j+1][0] - stroke[j][0]
                        dy = stroke[j+1][1] - stroke[j][1]
                        dirs.append(np.arctan2(dy, dx))
                    feat[11] = np.std(dirs) / np.pi
                
                stroke_features.append(feat)
            
            all_features.extend(stroke_features)
        
        return np.array(all_features) if all_features else np.zeros((0, self.feature_dim))
    
    def _bilstm_style_analysis(self, features):
        """
        Simulate BiLSTM processing on stroke sequences
        Analyzes forward and backward patterns
        """
        # Forward pass analysis (left-to-right writing)
        forward_trends = self._analyze_sequence_trends(features)
        
        # Backward pass analysis (right-to-left, for confirmation)
        backward_trends = self._analyze_sequence_trends(features[::-1])
        
        # Combine (BiLSTM-style fusion)
        combined = {
            'emotional_stability': (forward_trends['velocity_consistency'] + backward_trends['velocity_consistency']) / 2,
            'social_confidence': (forward_trends['stroke_boldness'] + backward_trends['stroke_boldness']) / 2,
            'stress_level': (forward_trends['pressure_variance'] + backward_trends['pressure_variance']) / 2,
            'optimism': (forward_trends['baseline_trend'] - backward_trends['baseline_trend']) / 2,
            'creativity': (forward_trends['curvature_complexity'] + backward_trends['curvature_complexity']) / 2,
            'attention_to_detail': forward_trends['precision'],
            'energy_level': forward_trends['velocity_mean'],
            'mood_stability': 1 - forward_trends['mood_swings']
        }
        
        return combined
    
    def _analyze_sequence_trends(self, features):
        """Analyze trends in stroke sequence"""
        if len(features) == 0:
            return {
                'velocity_consistency': 0.5,
                'stroke_boldness': 0.5,
                'pressure_variance': 0,
                'baseline_trend': 0,
                'curvature_complexity': 0,
                'precision': 0.5,
                'velocity_mean': 0.5,
                'mood_swings': 0
            }
        
        # Velocity analysis (feature 3)
        velocities = features[:, 3]
        velocity_mean = np.mean(velocities) if len(velocities) > 0 else 0
        velocity_std = np.std(velocities) if len(velocities) > 0 else 0
        velocity_consistency = 1 - min(velocity_std * 3, 1)
        
        # Pressure analysis (feature 2)
        pressures = features[:, 2]
        pressure_variance = np.var(pressures) if len(pressures) > 0 else 0
        
        # Boldness from pressure and width (feature 8)
        boldness = np.mean(features[:, 2]) * 0.6 + np.mean(features[:, 8]) * 0.4
        
        # Baseline trend (feature 10 - baseline deviation over time)
        baseline_devs = features[:, 10]
        if len(baseline_devs) > 10:
            # Fit line to see trend
            x = np.arange(len(baseline_devs))
            slope = np.polyfit(x, baseline_devs, 1)[0] if np.std(x) > 0 else 0
            baseline_trend = -slope * 10  # Negative slope = rising = optimistic
        else:
            baseline_trend = 0
        
        # Curvature complexity (feature 5 and 11)
        curvatures = features[:, 5]
        loops = features[:, 11]
        complexity = np.mean(curvatures) * 0.5 + np.mean(loops) * 0.5
        
        # Precision from consistency of small details
        local_densities = features[:, 6]
        precision = 1 - np.std(local_densities) if len(local_densities) > 0 else 0.5
        
        # Mood swings from acceleration variance (feature 4)
        accelerations = features[:, 4]
        mood_swings = np.var(accelerations) if len(accelerations) > 0 else 0
        
        return {
            'velocity_consistency': velocity_consistency,
            'stroke_boldness': boldness,
            'pressure_variance': pressure_variance,
            'baseline_trend': baseline_trend,
            'curvature_complexity': complexity,
            'precision': precision,
            'velocity_mean': velocity_mean,
            'mood_swings': mood_swings
        }
    
    def analyze(self, image_path):
        """Main analysis pipeline"""
        try:
            # Extract features
            features, skeleton, binary, pressure_map = self.extract_comprehensive_features(image_path)
            
            # BiLSTM-style analysis
            personality = self._bilstm_style_analysis(features)
            
            # Calculate traditional metrics
            angle = personality['optimism'] * 10
            pressure = 100 + (personality['stress_level'] + personality['energy_level']) * 75
            size = 15 + personality['social_confidence'] * 15
            density = 0.1 + (personality['stress_level'] + personality['attention_to_detail']) * 0.15
            slant = personality['creativity'] * 35
            
            # Sentiment score
            sentiment_score = (
                personality['optimism'] * 0.3 +
                personality['emotional_stability'] * 0.25 -
                personality['stress_level'] * 0.25 +
                personality['energy_level'] * 0.2
            )
            
            # Generate detailed traits
            traits = []
            
            # Optimism/Pessimism
            if personality['optimism'] > 0.3:
                traits.append("📈 Rising baseline → Optimistic outlook")
            elif personality['optimism'] < -0.3:
                traits.append("📉 Falling baseline → Pessimistic outlook")
            
            # Stress
            if personality['stress_level'] > 0.4:
                traits.append("⚡ High pressure variance → Stressed/Tense")
            elif personality['stress_level'] < -0.2:
                traits.append("🌊 Consistent pressure → Calm/Relaxed")
            
            # Confidence
            if personality['social_confidence'] > 0.3:
                traits.append("💪 Bold strokes → Confident personality")
            elif personality['social_confidence'] < -0.3:
                traits.append("📝 Fine strokes → Reserved/Introverted")
            
            # Creativity
            if personality['creativity'] > 0.3:
                traits.append("🎨 Complex curves → Creative thinker")
            elif personality['creativity'] < -0.1:
                traits.append("📐 Straight strokes → Practical/Logical")
            
            # Emotional stability
            if personality['emotional_stability'] > 0.3:
                traits.append("🎯 Consistent rhythm → Emotionally stable")
            elif personality['emotional_stability'] < -0.3:
                traits.append("🌪️ Erratic patterns → Emotional volatility")
            
            # Energy
            if personality['energy_level'] > 0.6:
                traits.append("⚡ Fast strokes → High energy")
            elif personality['energy_level'] < 0.3:
                traits.append("🐢 Slow strokes → Low energy/Thoughtful")
            
            # Attention to detail
            if personality['attention_to_detail'] > 0.4:
                traits.append("🔍 Precise details → Detail-oriented")
            
            if not traits:
                traits.append("⚖️ Balanced patterns → Neutral disposition")
            
            return {
                'bilstm_personality': {k: round(float(v), 3) for k, v in personality.items()},
                'angle': round(float(angle), 2),
                'pressure': round(float(pressure), 2),
                'size': round(float(size), 2),
                'density': round(float(density), 4),
                'slant': round(float(slant), 2),
                'g_score': round(float(sentiment_score * 2), 2),
                'g_traits': traits,
                'feature_stats': {
                    'sequence_length': int(len([f for f in features if np.any(f != 0)])),
                    'avg_pressure': round(float(np.mean(features[:, 2])), 3),
                    'avg_velocity': round(float(np.mean(features[:, 3])), 3),
                    'stroke_count': int(len(features) / 10) if len(features) > 0 else 0
                },
                'skeleton': skeleton,
                'binary': binary,
                'pressure_map': pressure_map,
                'method': 'Enhanced BiLSTM (12-Dimensional)'
            }
            
        except Exception as e:
            print(f"[BiLSTM Error] {e}")
            return self._fallback_analysis(image_path)
    
    def _fallback_analysis(self, image_path):
        """Traditional CV fallback"""
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 5:
            return {
                'angle': 0, 'pressure': 127, 'size': 20, 'density': 0.1, 'slant': 0,
                'g_score': 0, 'g_traits': ['Insufficient data'],
                'skeleton': thresh, 'binary': thresh, 'pressure_map': thresh,
                'bilstm_personality': None,
                'feature_stats': {},
                'method': 'Fallback (Error)'
            }
        
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        
        return {
            'angle': round(float(angle), 2),
            'pressure': 127,
            'size': 20,
            'density': round(float(np.count_nonzero(thresh) / thresh.size), 4),
            'slant': 0,
            'g_score': 1 if angle > 2 else (-1 if angle < -2 else 0),
            'g_traits': ['Basic analysis only'],
            'skeleton': thresh,
            'binary': thresh,
            'pressure_map': thresh,
            'bilstm_personality': None,
            'feature_stats': {},
            'method': 'Traditional CV (Fallback)'
        }

# Initialize analyzers
graphology_analyzer = EnhancedBiLSTMGraphology()

# ── OCR & Translation Pipeline ───────────────────────────────
class OCRTranslator:
    def __init__(self):
        self.groq_client = client
        
    def extract_text(self, image_path, image_data=None, mime_type=None):
        """
        Extract Kannada text using multiple methods:
        1. EasyOCR (if available)
        2. Groq Vision (fallback)
        """
        results = {
            'kannada_text': '',
            'english_text': '',
            'confidence': 'low',
            'ocr_method': 'None',
            'notes': ''
        }
        
        # Try EasyOCR first
        if EASYOCR_AVAILABLE and kannada_reader:
            try:
                print("[OCR] Trying EasyOCR...")
                ocr_result = kannada_reader.readtext(image_path, detail=1)
                
                if ocr_result:
                    texts = [item[1] for item in ocr_result]
                    confidences = [item[2] for item in ocr_result]
                    
                    kannada_text = ' '.join(texts)
                    avg_conf = np.mean(confidences) if confidences else 0
                    
                    results['kannada_text'] = kannada_text
                    results['confidence'] = 'high' if avg_conf > 0.8 else 'medium' if avg_conf > 0.5 else 'low'
                    results['ocr_method'] = 'EasyOCR'
                    results['ocr_confidence'] = float(avg_conf)
                    
                    print(f"[OCR] EasyOCR success: {kannada_text[:50]}...")
            except Exception as e:
                print(f"[OCR] EasyOCR failed: {e}")
        
        # Fallback to Groq if EasyOCR failed or not available
        if not results['kannada_text'] and image_data:
            try:
                print("[OCR] Trying Groq Vision...")
                groq_result = self._groq_ocr(image_data, mime_type)
                results.update(groq_result)
                results['ocr_method'] = 'Groq Vision'
            except Exception as e:
                print(f"[OCR] Groq failed: {e}")
        
        return results
    
    def _groq_ocr(self, image_data, mime_type):
        """Groq Vision OCR"""
        image_b64 = base64.b64encode(image_data).decode('utf-8')
        
        response = self.groq_client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}
                    },
                    {
                        "type": "text",
                        "text": """You are an expert in Kannada language.

Analyze this handwritten Kannada image and:
1. Extract ALL Kannada text exactly as written
2. Provide English translation
3. Rate confidence (high/medium/low)

Respond ONLY in this JSON format:
{
  "extracted_kannada": "ಕನ್ನಡ ಪಠ್ಯ",
  "english_translation": "English translation",
  "confidence": "high/medium/low",
  "notes": "any observations"
}"""
                    }
                ]
            }],
            max_tokens=1024
        )
        
        text = response.choices[0].message.content.strip()
        # Clean up markdown
        if text.startswith("```"):
            parts = text.split("```")
            text = parts[1] if len(parts) > 1 else text
            if text.startswith("json"):
                text = text[4:]
        
        result = json.loads(text.strip())
        return {
            'kannada_text': result.get('extracted_kannada', ''),
            'english_text': result.get('english_translation', ''),
            'confidence': result.get('confidence', 'low'),
            'notes': result.get('notes', '')
        }
    
    def translate(self, text, source='kn', target='en'):
        """Translate text using available methods"""
        if not text:
            return ''
        
        # Try Google Translator
        if TRANSLATOR_AVAILABLE:
            try:
                translator = GoogleTranslator(source=source, target=target)
                return translator.translate(text)
            except Exception as e:
                print(f"[Translate] Google failed: {e}")
        
        # Fallback: return as-is (Groq already provides translation)
        return text

ocr_translator = OCRTranslator()

# ── Text Sentiment Analysis ──────────────────────────────────
class TextSentimentAnalyzer:
    def __init__(self):
        self.model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
        self.tokenizer = None
        self.model = None
        
        if TRANSFORMERS_AVAILABLE:
            try:
                print("[Sentiment] Loading XLM-RoBERTa...")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                print("[Sentiment] Loaded!")
            except Exception as e:
                print(f"[Sentiment] Load error: {e}")
    
    def predict(self, text):
        if not self.model or not text.strip():
            return self._fallback(text)
        
        try:
            encoded = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
            output = self.model(**encoded)
            scores = softmax(output[0][0].detach().numpy())
            
            labels = ['Negative', 'Neutral', 'Positive']
            ranking = np.argsort(scores)[::-1]
            label = labels[ranking[0]]
            conf = scores[ranking[0]]
            
            score_map = {'Negative': -2, 'Neutral': 0, 'Positive': 2}
            score = score_map[label] * (0.5 + 0.5 * conf)
            
            traits = [
                f"XLM-RoBERTa: {label} ({conf:.1%})",
                f"All scores: Neg={scores[0]:.2f}, Neu={scores[1]:.2f}, Pos={scores[2]:.2f}"
            ]
            
            return round(score, 2), traits, label.upper()
        except:
            return self._fallback(text)
    
    def _fallback(self, text):
        # Keyword-based fallback
        pos_words = ['ಸಂತೋಷ', 'ಪ್ರೀತಿ', 'ಒಳ್ಳೆಯ', 'happy', 'joy', 'good', 'great', 'excellent', 'love']
        neg_words = ['ದುಃಖ', 'ಕೋಪ', 'ಕಷ್ಟ', 'sad', 'anger', 'bad', 'terrible', 'hate', 'worst']
        
        score = sum(1 for w in pos_words if w in text.lower()) - sum(1 for w in neg_words if w in text.lower())
        sentiment = 'POSITIVE' if score > 0 else 'NEGATIVE' if score < 0 else 'NEUTRAL'
        
        traits = []
        if score > 0:
            traits.append(f"Positive keywords detected: +{score}")
        elif score < 0:
            traits.append(f"Negative keywords detected: {score}")
        else:
            traits.append("No strong sentiment keywords")
        
        return score, traits, sentiment

sentiment_analyzer = TextSentimentAnalyzer()

# ── Helper Functions ────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_mime_type(filename):
    ext = filename.rsplit('.', 1)[1].lower()
    return {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'png': 'image/png'}.get(ext, 'image/jpeg')

def img_to_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def encode_img(img):
    if len(img.shape) == 2:  # Grayscale
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    _, buf = cv2.imencode('.jpg', img)
    return base64.b64encode(buf).decode('utf-8')

def normalize_img(img):
    """Normalize image for display"""
    if img.dtype != np.uint8:
        img = (img / img.max() * 255).astype(np.uint8) if img.max() > 0 else img.astype(np.uint8)
    return img

# ── Main Analysis Pipeline ───────────────────────────────────
def analyze_image(img_path, use_ocr=True, image_data=None, mime_type=None):
    """Complete analysis pipeline"""
    print(f"\n{'='*50}")
    print(f"Analyzing: {os.path.basename(img_path)}")
    print(f"{'='*50}")
    
    # 1. BiLSTM Graphology
    print("[1/4] BiLSTM Graphology Analysis...")
    g_result = graphology_analyzer.analyze(img_path)
    print(f"      Method: {g_result['method']}")
    print(f"      Personality: {g_result['bilstm_personality']}")
    
    # 2. OCR
    ocr_result = {
        'kannada_text': '',
        'english_text': '',
        'confidence': 'low',
        'ocr_method': 'Skipped',
        'notes': ''
    }
    
    if use_ocr:
        print("[2/4] OCR...")
        ocr_result = ocr_translator.extract_text(img_path, image_data, mime_type)
        print(f"      Method: {ocr_result['ocr_method']}")
        print(f"      Text: {ocr_result['kannada_text'][:50]}...")
        
        # Translate if needed and not already translated
        if ocr_result['kannada_text'] and not ocr_result['english_text']:
            print("[3/4] Translation...")
            ocr_result['english_text'] = ocr_translator.translate(ocr_result['kannada_text'])
            print(f"      English: {ocr_result['english_text'][:50]}...")
    else:
        print("[2/4] OCR skipped (dataset mode)")
    
    # 3. Text Sentiment
    print("[4/4] Text Sentiment...")
    combined_text = f"{ocr_result['kannada_text']} {ocr_result['english_text']}".strip()
    t_score, t_traits, text_sentiment = sentiment_analyzer.predict(combined_text)
    print(f"      Score: {t_score}, Sentiment: {text_sentiment}")
    
    # 4. Fusion
    conf_map = {'high': 1.0, 'medium': 0.6, 'low': 0.3}
    text_weight_factor = conf_map.get(ocr_result['confidence'], 0.3)
    
    if not ocr_result['kannada_text'].strip():
        text_weight_factor = 0.0
    
    weight_graph = 0.6 + (0.4 * (1 - text_weight_factor))
    weight_text = 0.4 * text_weight_factor
    
    total = weight_graph + weight_text
    weight_graph /= total
    weight_text /= total
    
    combined_score = round((g_result['g_score'] * weight_graph) + (t_score * weight_text), 2)
    
    # Final sentiment decision
    if ocr_result['confidence'] == 'high' and text_sentiment != 'NEUTRAL':
        final_sentiment = text_sentiment
    else:
        final_sentiment = 'POSITIVE' if combined_score >= 0.5 else 'NEGATIVE' if combined_score <= -0.5 else 'NEUTRAL'
    
    print(f"\n[RESULT] Sentiment: {final_sentiment} (Score: {combined_score})")
    print(f"         Fusion: Graphology {weight_graph*100:.0f}% | Text {weight_text*100:.0f}%")
    print(f"{'='*50}\n")
    
    return {
        # Text results
        'kannada_text': ocr_result['kannada_text'],
        'english_text': ocr_result['english_text'],
        'ocr_confidence': ocr_result['confidence'],
        'ocr_method': ocr_result['ocr_method'],
        'ocr_notes': ocr_result['notes'],
        
        # Graphology results
        'angle': g_result['angle'],
        'pressure': g_result['pressure'],
        'size': g_result['size'],
        'density': g_result['density'],
        'slant': g_result['slant'],
        'g_score': g_result['g_score'],
        'g_traits': g_result['g_traits'],
        'graphology_method': g_result['method'],
        'bilstm_personality': g_result['bilstm_personality'],
        'feature_stats': g_result['feature_stats'],
        
        # Sentiment results
        't_score': t_score,
        't_traits': t_traits,
        'text_sentiment': text_sentiment,
        'combined_score': combined_score,
        'final_sentiment': final_sentiment,
        'fusion_weights': {
            'graphology': round(weight_graph, 2),
            'text': round(weight_text, 2)
        },
        
        # Images
        'original_image': img_to_b64(img_path),
        'skeleton_image': encode_img(normalize_img(g_result['skeleton'])),
        'binary_image': encode_img(g_result['binary']),
        'pressure_map': encode_img(normalize_img(g_result['pressure_map']))
    }

# ── HTML Template ─────────────────────────────────────────────
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>BiLSTM Graphology + OCR + Translation</title>
  <style>
    :root {
      --ink: #1a1208; --paper: #faf7f2; --parchment: #f0ebe0;
      --saffron: #e8892a; --deep-red: #8b2635; --gold: #c9933a;
      --muted: #7a6e5f; --border: #d4c9b5;
      --bilstm: #2d6a4f; --ai: #6b4c9a; --ocr: #e76f51;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: var(--paper);
      color: var(--ink);
      line-height: 1.6;
    }
    .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
    
    header {
      text-align: center;
      padding: 2rem 0;
      border-bottom: 2px solid var(--border);
      margin-bottom: 2rem;
    }
    h1 { font-size: 2.5rem; margin-bottom: 0.5rem; }
    h1 em { color: var(--saffron); font-style: normal; }
    .subtitle { color: var(--muted); font-size: 1.1rem; }
    .badges { margin-top: 1rem; display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
    .badge {
      padding: 5px 15px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .badge.bilstm { background: rgba(45,106,79,0.1); color: var(--bilstm); border: 1px solid var(--bilstm); }
    .badge.ocr { background: rgba(231,111,81,0.1); color: var(--ocr); border: 1px solid var(--ocr); }
    .badge.ai { background: rgba(107,76,154,0.1); color: var(--ai); border: 1px solid var(--ai); }
    
    .upload-section {
      background: var(--parchment);
      border: 2px dashed var(--border);
      border-radius: 16px;
      padding: 3rem;
      text-align: center;
      margin-bottom: 2rem;
      cursor: pointer;
      transition: all 0.3s;
    }
    .upload-section:hover { border-color: var(--saffron); background: #f5ede0; }
    .upload-section.dragover { border-color: var(--saffron); background: #f5ede0; transform: scale(1.02); }
    #fileInput { display: none; }
    
    .btn {
      background: var(--ink);
      color: var(--paper);
      border: none;
      padding: 1rem 2rem;
      border-radius: 8px;
      font-size: 1rem;
      cursor: pointer;
      width: 100%;
      transition: all 0.3s;
    }
    .btn:hover:not(:disabled) { background: #2e2416; transform: translateY(-2px); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn.loading { position: relative; color: transparent; }
    .btn.loading::after {
      content: ''; position: absolute; width: 20px; height: 20px;
      top: 50%; left: 50%; margin: -10px 0 0 -10px;
      border: 2px solid var(--paper); border-top-color: transparent;
      border-radius: 50%; animation: spin 1s linear infinite;
    }
    
    @keyframes spin { to { transform: rotate(360deg); } }
    
    .results { display: none; margin-top: 2rem; }
    .results.active { display: block; animation: fadeIn 0.5s; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
    
    .sentiment-banner {
      border-radius: 16px; padding: 2rem; text-align: center; margin-bottom: 2rem;
      border: 3px solid;
    }
    .sentiment-banner.positive { background: rgba(45,106,79,0.1); border-color: var(--bilstm); color: var(--bilstm); }
    .sentiment-banner.negative { background: rgba(139,38,53,0.1); border-color: var(--deep-red); color: var(--deep-red); }
    .sentiment-banner.neutral { background: rgba(201,147,58,0.1); border-color: var(--gold); color: var(--gold); }
    .sentiment-emoji { font-size: 4rem; margin-bottom: 0.5rem; }
    .sentiment-label { font-size: 2rem; font-weight: bold; }
    .sentiment-score { font-size: 1.1rem; margin-top: 0.5rem; opacity: 0.8; }
    
    .section { margin-bottom: 2rem; }
    .section-title {
      font-size: 1.2rem; font-weight: 600; margin-bottom: 1rem;
      display: flex; align-items: center; gap: 0.5rem;
    }
    
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
    .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }
    @media (max-width: 768px) { .grid-2, .grid-4 { grid-template-columns: 1fr; } }
    
    .card {
      background: white;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .card-header {
      background: var(--parchment);
      padding: 1rem;
      font-weight: 600;
      font-size: 0.9rem;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--muted);
      border-bottom: 1px solid var(--border);
    }
    .card-body { padding: 1.5rem; }
    
    .text-display {
      font-size: 1.3rem;
      line-height: 1.8;
      min-height: 60px;
    }
    .kannada-text { font-family: 'Noto Sans Kannada', sans-serif; color: var(--ink); }
    .english-text { color: var(--muted); font-style: italic; }
    
    .metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 1rem; }
    .metric {
      text-align: center; padding: 1rem;
      background: var(--parchment); border-radius: 8px;
    }
    .metric-value {
      font-size: 1.8rem; font-weight: bold; font-family: 'Courier New', monospace;
      color: var(--ink);
    }
    .metric-label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; margin-top: 0.3rem; }
    
    .personality-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
    }
    .personality-item {
      display: flex; justify-content: space-between; align-items: center;
      padding: 1rem; background: var(--parchment); border-radius: 8px;
    }
    .personality-name { font-size: 0.9rem; color: var(--muted); }
    .personality-value {
      font-size: 1.2rem; font-weight: bold; font-family: monospace;
    }
    .personality-value.positive { color: var(--bilstm); }
    .personality-value.negative { color: var(--deep-red); }
    
    .traits { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem; }
    .trait {
      padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.85rem;
      background: var(--paper); border: 1px solid var(--border);
    }
    .trait.bilstm { border-color: var(--bilstm); color: var(--bilstm); background: rgba(45,106,79,0.05); }
    .trait.ocr { border-color: var(--ocr); color: var(--ocr); background: rgba(231,111,81,0.05); }
    .trait.ai { border-color: var(--ai); color: var(--ai); background: rgba(107,76,154,0.05); }
    
    .image-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1rem 0; }
    @media (max-width: 1024px) { .image-grid { grid-template-columns: repeat(2, 1fr); } }
    .image-box img {
      width: 100%; height: 200px; object-fit: contain;
      background: var(--parchment); border-radius: 8px; padding: 0.5rem;
    }
    .image-label {
      text-align: center; font-size: 0.8rem; color: var(--muted);
      margin-top: 0.5rem;
    }
    
    .fusion-bar {
      height: 12px; border-radius: 6px; display: flex; overflow: hidden;
      margin: 1rem 0; background: var(--border);
    }
    .fusion-segment { height: 100%; transition: width 0.5s; }
    .fusion-segment.graphology { background: var(--saffron); }
    .fusion-segment.text { background: var(--ai); }
    
    .confidence-badge {
      display: inline-block; padding: 4px 12px; border-radius: 12px;
      font-size: 0.75rem; font-weight: 600; text-transform: uppercase;
    }
    .conf-high { background: rgba(45,106,79,0.2); color: var(--bilstm); }
    .conf-medium { background: rgba(201,147,58,0.2); color: var(--gold); }
    .conf-low { background: rgba(139,38,53,0.2); color: var(--deep-red); }
    
    .filename-input {
      display: flex; gap: 1rem; margin-bottom: 2rem;
    }
    .filename-input input {
      flex: 1; padding: 1rem; border: 1px solid var(--border);
      border-radius: 8px; font-size: 1rem;
    }
    
    .tabs { display: flex; gap: 1rem; margin-bottom: 2rem; border-bottom: 2px solid var(--border); }
    .tab {
      padding: 1rem 2rem; cursor: pointer; border-bottom: 3px solid transparent;
      margin-bottom: -2px; font-weight: 500;
    }
    .tab.active { border-bottom-color: var(--saffron); color: var(--saffron); }
    .tab-content { display: none; }
    .tab-content.active { display: block; }
    
    .loading-overlay {
      position: fixed; top: 0; left: 0; right: 0; bottom: 0;
      background: rgba(250,247,242,0.9);
      display: none; justify-content: center; align-items: center;
      flex-direction: column; z-index: 1000;
    }
    .loading-overlay.active { display: flex; }
    .spinner-large {
      width: 60px; height: 60px;
      border: 4px solid var(--border);
      border-top-color: var(--saffron);
      border-radius: 50%;
      animation: spin 1s linear infinite;
    }
    .loading-text { margin-top: 1rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="loading-overlay" id="loadingOverlay">
    <div class="spinner-large"></div>
    <div class="loading-text">Processing with BiLSTM + OCR...</div>
  </div>

  <div class="container">
    <header>
      <h1>🧠 BiLSTM <em>Graphology</em> + OCR</h1>
      <p class="subtitle">12-Dimensional Stroke Analysis with Kannada OCR & Translation</p>
      <div class="badges">
        <span class="badge bilstm">BiLSTM 12-Features</span>
        <span class="badge ocr">EasyOCR + Groq</span>
        <span class="badge ai">XLM-RoBERTa</span>
      </div>
    </header>

    <div class="tabs">
      <div class="tab active" onclick="switchTab('upload')">📁 Upload Image</div>
      <div class="tab" onclick="switchTab('filename')">🔍 Dataset Search</div>
    </div>

    <div class="tab-content active" id="tab-upload">
      <div class="upload-section" id="dropZone">
        <h2>📤 Drop Kannada Handwriting Here</h2>
        <p style="color: var(--muted); margin-top: 0.5rem;">or click to browse (JPG, PNG)</p>
        <input type="file" id="fileInput" accept="image/*">
      </div>
      <button class="btn" id="analyzeBtn" disabled onclick="analyze('upload')">
        Analyze with BiLSTM + OCR
      </button>
    </div>

    <div class="tab-content" id="tab-filename">
      <div class="filename-input">
        <input type="text" id="filenameInput" placeholder="Enter filename (e.g., 1000766)">
        <button class="btn" style="width: auto;" onclick="analyze('filename')">Search & Analyze</button>
      </div>
    </div>

    <div class="results" id="results">
      <!-- Sentiment Result -->
      <div class="sentiment-banner" id="sentimentBanner">
        <div class="sentiment-emoji" id="sentimentEmoji">😐</div>
        <div class="sentiment-label" id="sentimentLabel">NEUTRAL</div>
        <div class="sentiment-score" id="sentimentScore">Combined Score: 0.0</div>
      </div>

      <!-- OCR Results -->
      <div class="section">
        <div class="section-title">📝 OCR & Translation Results</div>
        <div class="grid-2">
          <div class="card">
            <div class="card-header">
              Kannada Text
              <span class="confidence-badge" id="ocrConfidence" style="float: right;">low</span>
            </div>
            <div class="card-body">
              <div class="text-display kannada-text" id="kannadaText">—</div>
              <div style="margin-top: 0.5rem; font-size: 0.8rem; color: var(--muted);">
                Method: <span id="ocrMethod">—</span>
              </div>
            </div>
          </div>
          <div class="card">
            <div class="card-header">English Translation</div>
            <div class="card-body">
              <div class="text-display english-text" id="englishText">—</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Visual Analysis -->
      <div class="section">
        <div class="section-title">🔍 Visual Analysis</div>
        <div class="image-grid">
          <div class="image-box">
            <img id="imgOriginal" src="" alt="Original">
            <div class="image-label">Original</div>
          </div>
          <div class="image-box">
            <img id="imgSkeleton" src="" alt="Skeleton">
            <div class="image-label">BiLSTM Skeleton</div>
          </div>
          <div class="image-box">
            <img id="imgBinary" src="" alt="Binary">
            <div class="image-label">Binary</div>
          </div>
          <div class="image-box">
            <img id="imgPressure" src="" alt="Pressure">
            <div class="image-label">Pressure Map</div>
          </div>
        </div>
      </div>

      <!-- BiLSTM Personality -->
      <div class="section" id="personalitySection">
        <div class="section-title">🧬 BiLSTM 8-Dimensional Personality Profile</div>
        <div class="card">
          <div class="card-body">
            <div class="personality-grid" id="personalityGrid"></div>
          </div>
        </div>
      </div>

      <!-- Metrics -->
      <div class="section">
        <div class="section-title">📊 Handwriting Metrics</div>
        <div class="card">
          <div class="card-body">
            <div class="metric-grid">
              <div class="metric">
                <div class="metric-value" id="mAngle">-</div>
                <div class="metric-label">Baseline Angle (°)</div>
              </div>
              <div class="metric">
                <div class="metric-value" id="mPressure">-</div>
                <div class="metric-label">Pressure</div>
              </div>
              <div class="metric">
                <div class="metric-value" id="mSize">-</div>
                <div class="metric-label">Letter Size</div>
              </div>
              <div class="metric">
                <div class="metric-value" id="mDensity">-</div>
                <div class="metric-label">Density</div>
              </div>
              <div class="metric">
                <div class="metric-value" id="mSlant">-</div>
                <div class="metric-label">Slant (°)</div>
              </div>
              <div class="metric">
                <div class="metric-value" id="mStrokes">-</div>
                <div class="metric-label">Stroke Points</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Scores -->
      <div class="section">
        <div class="section-title">⚖️ Sentiment Fusion</div>
        <div class="grid-2">
          <div class="card">
            <div class="card-header">Score Breakdown</div>
            <div class="card-body">
              <div class="metric-grid">
                <div class="metric">
                  <div class="metric-value" id="gScore">-</div>
                  <div class="metric-label">Graphology</div>
                </div>
                <div class="metric">
                  <div class="metric-value" id="tScore">-</div>
                  <div class="metric-label">Text NLP</div>
                </div>
                <div class="metric">
                  <div class="metric-value" id="cScore">-</div>
                  <div class="metric-label">Combined</div>
                </div>
              </div>
              <div class="fusion-bar" id="fusionBar"></div>
              <div style="display: flex; justify-content: space-between; font-size: 0.9rem; color: var(--muted);">
                <span>📝 BiLSTM: <strong id="wGraph">60%</strong></span>
                <span>🤖 NLP: <strong id="wText">40%</strong></span>
              </div>
            </div>
          </div>
          <div class="card">
            <div class="card-header">Analysis Method</div>
            <div class="card-body">
              <p id="graphologyMethod" style="color: var(--muted);">—</p>
              <div style="margin-top: 1rem; font-size: 0.85rem; color: var(--muted);">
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
          <div class="card">
            <div class="card-header">BiLSTM Graphological Analysis</div>
            <div class="card-body">
              <div class="traits" id="gTraits"></div>
            </div>
          </div>
          <div class="card">
            <div class="card-header">XLM-RoBERTa NLP Analysis</div>
            <div class="card-body">
              <div class="traits" id="tTraits"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const analyzeBtn = document.getElementById('analyzeBtn');
    let selectedFile = null;

    // Drag and drop
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('dragover');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
    });
    dropZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => {
      if (e.target.files[0]) handleFile(e.target.files[0]);
    });

    function handleFile(file) {
      selectedFile = file;
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = `Analyze "${file.name}"`;
    }

    function switchTab(tab) {
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
      event.target.classList.add('active');
      document.getElementById('tab-' + tab).classList.add('active');
    }

    async function analyze(mode) {
      const loading = document.getElementById('loadingOverlay');
      loading.classList.add('active');
      
      try {
        let res, data;
        
        if (mode === 'upload') {
          if (!selectedFile) throw new Error('No file selected');
          const formData = new FormData();
          formData.append('image', selectedFile);
          res = await fetch('/analyze', { method: 'POST', body: formData });
        } else {
          const filename = document.getElementById('filenameInput').value.trim();
          if (!filename) throw new Error('Enter filename');
          res = await fetch('/analyze_filename', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ filename })
          });
        }
        
        data = await res.json();
        if (data.error) throw new Error(data.error);
        
        displayResults(data);
      } catch (err) {
        alert('Error: ' + err.message);
      } finally {
        loading.classList.remove('active');
      }
    }

    function displayResults(data) {
      document.getElementById('results').classList.add('active');
      
      // Sentiment
      const banner = document.getElementById('sentimentBanner');
      const emojis = { POSITIVE: '😊', NEGATIVE: '😔', NEUTRAL: '😐' };
      banner.className = 'sentiment-banner ' + data.final_sentiment.toLowerCase();
      document.getElementById('sentimentEmoji').textContent = emojis[data.final_sentiment];
      document.getElementById('sentimentLabel').textContent = data.final_sentiment;
      document.getElementById('sentimentScore').textContent = `Combined Score: ${data.combined_score}`;
      
      // OCR
      document.getElementById('kannadaText').textContent = data.kannada_text || '(no text detected)';
      document.getElementById('englishText').textContent = data.english_text || '(no translation)';
      document.getElementById('ocrMethod').textContent = data.ocr_method;
      
      const confBadge = document.getElementById('ocrConfidence');
      confBadge.textContent = data.ocr_confidence;
      confBadge.className = 'confidence-badge conf-' + data.ocr_confidence;
      
      // Images
      document.getElementById('imgOriginal').src = 'data:image/jpeg;base64,' + data.original_image;
      document.getElementById('imgSkeleton').src = 'data:image/jpeg;base64,' + data.skeleton_image;
      document.getElementById('imgBinary').src = 'data:image/jpeg;base64,' + data.binary_image;
      document.getElementById('imgPressure').src = 'data:image/jpeg;base64,' + data.pressure_map;
      
      // Personality
      if (data.bilstm_personality) {
        document.getElementById('personalitySection').style.display = 'block';
        const grid = document.getElementById('personalityGrid');
        const p = data.bilstm_personality;
        const items = [
          {k: 'emotional_stability', n: 'Emotional Stability'},
          {k: 'social_confidence', n: 'Social Confidence'},
          {k: 'stress_level', n: 'Stress Level'},
          {k: 'optimism', n: 'Optimism'},
          {k: 'creativity', n: 'Creativity'},
          {k: 'attention_to_detail', n: 'Attention to Detail'},
          {k: 'energy_level', n: 'Energy Level'},
          {k: 'mood_stability', n: 'Mood Stability'}
        ];
        grid.innerHTML = items.map(item => {
          const val = p[item.k];
          const cls = val > 0.2 ? 'positive' : (val < -0.2 ? 'negative' : '');
          return `<div class="personality-item">
            <span class="personality-name">${item.n}</span>
            <span class="personality-value ${cls}">${val.toFixed(2)}</span>
          </div>`;
        }).join('');
      } else {
        document.getElementById('personalitySection').style.display = 'none';
      }
      
      // Metrics
      document.getElementById('mAngle').textContent = data.angle.toFixed(1);
      document.getElementById('mPressure').textContent = data.pressure.toFixed(0);
      document.getElementById('mSize').textContent = data.size.toFixed(1);
      document.getElementById('mDensity').textContent = data.density.toFixed(3);
      document.getElementById('mSlant').textContent = data.slant.toFixed(1);
      document.getElementById('mStrokes').textContent = data.feature_stats?.sequence_length || '-';
      
      // Scores
      document.getElementById('gScore').textContent = data.g_score;
      document.getElementById('tScore').textContent = data.t_score;
      document.getElementById('cScore').textContent = data.combined_score;
      
      // Fusion bar
      const wg = data.fusion_weights.graphology;
      const wt = data.fusion_weights.text;
      document.getElementById('fusionBar').innerHTML = 
        `<div class="fusion-segment graphology" style="width: ${wg*100}%"></div>
         <div class="fusion-segment text" style="width: ${wt*100}%"></div>`;
      document.getElementById('wGraph').textContent = (wg*100).toFixed(0) + '%';
      document.getElementById('wText').textContent = (wt*100).toFixed(0) + '%';
      
      // Method info
      document.getElementById('graphologyMethod').textContent = data.graphology_method;
      document.getElementById('featurePoints').textContent = data.feature_stats?.sequence_length || 'N/A';
      document.getElementById('avgPressure').textContent = data.feature_stats?.avg_pressure || 'N/A';
      document.getElementById('avgVelocity').textContent = data.feature_stats?.avg_velocity || 'N/A';
      
      // Traits
      document.getElementById('gTraits').innerHTML = data.g_traits.map(t => 
        `<span class="trait bilstm">${t}</span>`).join('');
      document.getElementById('tTraits').innerHTML = data.t_traits.map(t => 
        `<span class="trait ai">${t}</span>`).join('');
      
      // Scroll to results
      document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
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
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        temp_path = r'D:\kannada_app\temp_upload.jpg'
        file.save(temp_path)
        
        image_data = open(temp_path, 'rb').read()
        mime_type = get_mime_type(file.filename)
        
        result = analyze_image(temp_path, True, image_data, mime_type)
        return jsonify(result)
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/analyze_filename', methods=['POST'])
def analyze_filename():
    try:
        data = request.get_json()
        filename = data.get('filename', '').strip()
        if not filename:
            return jsonify({'error': 'No filename provided'}), 400
        
        if not filename.endswith('.jpg'):
            filename += '.jpg'
        
        img_path = os.path.join(IMG_PATH, filename)
        if not os.path.exists(img_path):
            return jsonify({'error': f'Image not found: {filename}'}), 404
        
        result = analyze_image(img_path, False)
        
        # Check for dataset label
        stem = os.path.splitext(filename)[0]
        lbl_path = os.path.join(LBL_PATH, stem + '.txt')
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r', encoding='utf-8') as f:
                kannada_word = f.read().strip()
            result['kannada_text'] = kannada_word
            result['ocr_method'] = 'Dataset Label'
            result['ocr_confidence'] = 'high'
            t_score, t_traits, text_sent = sentiment_analyzer.predict(kannada_word)
            result['t_score'] = t_score
            result['t_traits'] = t_traits
            result['combined_score'] = round((result['g_score'] * 0.6) + (t_score * 0.4), 2)
            result['final_sentiment'] = text_sent if text_sent != 'NEUTRAL' else (
                'POSITIVE' if result['combined_score'] >= 0.5 else 'NEGATIVE' if result['combined_score'] <= -0.5 else 'NEUTRAL')
        
        return jsonify(result)
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/status')
def status():
    return jsonify({
        'easyocr_available': EASYOCR_AVAILABLE,
        'transformers_available': TRANSFORMERS_AVAILABLE,
        'translator_available': TRANSLATOR_AVAILABLE,
        'kannada_reader_loaded': kannada_reader is not None
    })

if __name__ == '__main__':
    print("="*60)
    print("🧠 BiLSTM Graphology + OCR + Translation System")
    print("="*60)
    print(f"📊 Features: 12-dimensional stroke analysis")
    print(f"🔍 OCR: {'EasyOCR + Groq' if EASYOCR_AVAILABLE else 'Groq Vision only'}")
    print(f"🈯 Translation: {'Google + Groq' if TRANSLATOR_AVAILABLE else 'Groq only'}")
    print(f"🤖 NLP: {'XLM-RoBERTa' if TRANSFORMERS_AVAILABLE else 'Keyword fallback'}")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)