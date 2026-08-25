import os
import json
import base64
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from groq import Groq

API_KEY = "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"  # <-- paste your key here

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'}

client = Groq(api_key=API_KEY)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_mime_type(filename):
    ext = filename.rsplit('.', 1)[1].lower()
    mapping = {
        'jpg': 'image/jpeg', 'jpeg': 'image/jpeg',
        'png': 'image/png', 'gif': 'image/gif',
        'webp': 'image/webp', 'bmp': 'image/bmp'
    }
    return mapping.get(ext, 'image/jpeg')

def translate_kannada_image(image_data: bytes, mime_type: str) -> dict:
    image_b64 = base64.b64encode(image_data).decode('utf-8')

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": """You are an expert in Kannada language, handwriting analysis, and sentiment interpretation.

Analyze this image and:
1. Extract ALL Kannada text visible in the image
2. Provide an accurate English translation
3. Determine the sentiment of the text (positive, neutral, negative, emotional tone)
4. Analyze handwriting style (neat/messy, slant, pressure, spacing)
5. Generate a unique writer persona based on BOTH sentiment and handwriting style
6. Create a unique persona_id for this upload

Respond in this exact JSON format with no extra text:
{
  "extracted_kannada": "the exact Kannada text from the image",
  "english_translation": "the accurate English translation",
  "sentiment": "positive/negative/neutral with tone",
  "writer_persona": "a short creative description of the writer (not a real identity)",
  "persona_id": "a unique identifier string",
  "confidence": "high/medium/low",
  "notes": "any relevant notes or empty string"
}"""
                    }
                ]
            }
        ],
        max_tokens=1024
    )

    text = response.choices[0].message.content.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Kannada Translator</title>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Serif+Kannada:wght@400;600&family=Playfair+Display:ital,wght@0,700;1,400&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --ink: #1a1208; --paper: #faf7f2; --parchment: #f0ebe0;
      --saffron: #e8892a; --deep-red: #8b2635; --gold: #c9933a;
      --muted: #7a6e5f; --border: #d4c9b5; --success: #2d6a4f;
    }
    body { font-family: 'DM Sans', sans-serif; background: var(--paper); color: var(--ink); min-height: 100vh; }
    body::before {
      content: ''; position: fixed; inset: 0; pointer-events: none; z-index: 0;
      background: radial-gradient(ellipse at 20% 10%, rgba(232,137,42,0.06) 0%, transparent 50%),
                  radial-gradient(ellipse at 80% 90%, rgba(139,38,53,0.05) 0%, transparent 50%);
    }
    .page { position: relative; z-index: 1; max-width: 860px; margin: 0 auto; padding: 2rem 1.5rem 4rem; }
    header { text-align: center; padding: 3rem 0 2.5rem; }
    .script-accent { font-family: 'Noto Serif Kannada', serif; font-size: 2rem; color: var(--saffron); display: block; margin-bottom: 0.5rem; opacity: 0.85; }
    h1 { font-family: 'Playfair Display', serif; font-size: clamp(2.2rem, 5vw, 3.2rem); font-weight: 700; }
    h1 em { font-style: italic; color: var(--saffron); }
    .subtitle { margin-top: 0.75rem; font-size: 1rem; color: var(--muted); font-weight: 300; }
    .divider { width: 60px; height: 2px; background: linear-gradient(90deg, transparent, var(--gold), transparent); margin: 1.5rem auto; }
    .drop-zone {
      border: 1.5px dashed var(--border); border-radius: 16px; background: var(--parchment);
      padding: 3rem 2rem; text-align: center; cursor: pointer; transition: all 0.25s ease; position: relative; overflow: hidden;
    }
    .drop-zone::before {
      content: ''; position: absolute; inset: 0; opacity: 0; transition: opacity 0.3s;
      background: radial-gradient(ellipse at center, rgba(232,137,42,0.04) 0%, transparent 70%);
    }
    .drop-zone:hover, .drop-zone.drag-over { border-color: var(--saffron); background: #f5ede0; }
    .drop-zone:hover::before, .drop-zone.drag-over::before { opacity: 1; }
    .drop-icon {
      width: 56px; height: 56px; margin: 0 auto 1rem; background: var(--paper);
      border-radius: 50%; display: flex; align-items: center; justify-content: center;
      border: 1.5px solid var(--border); font-size: 1.5rem; transition: transform 0.2s, border-color 0.2s;
    }
    .drop-zone:hover .drop-icon { transform: scale(1.08); border-color: var(--saffron); }
    .drop-text { font-size: 0.95rem; color: var(--muted); line-height: 1.6; }
    .drop-text strong { color: var(--saffron); font-weight: 500; cursor: pointer; }
    .drop-formats { font-size: 0.78rem; color: var(--border); margin-top: 0.4rem; letter-spacing: 0.05em; text-transform: uppercase; }
    #fileInput { display: none; }
    .preview-wrap { display: none; margin-top: 1rem; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; background: var(--parchment); }
    .preview-wrap.visible { display: block; animation: fadeUp 0.3s ease; }
    .preview-header { display: flex; align-items: center; justify-content: space-between; padding: 0.6rem 1rem; background: var(--paper); border-bottom: 1px solid var(--border); font-size: 0.82rem; color: var(--muted); }
    .preview-filename { font-family: 'DM Mono', monospace; font-size: 0.78rem; }
    .btn-clear { background: none; border: none; color: var(--muted); cursor: pointer; font-size: 0.82rem; padding: 2px 8px; border-radius: 4px; transition: color 0.2s; }
    .btn-clear:hover { color: var(--deep-red); }
    #previewImg { width: 100%; max-height: 360px; object-fit: contain; display: block; padding: 1rem; }
    .btn-translate {
      width: 100%; padding: 0.9rem; background: var(--ink); color: var(--paper); border: none;
      border-radius: 10px; font-family: 'DM Sans', sans-serif; font-size: 1rem; font-weight: 500;
      cursor: pointer; letter-spacing: 0.03em; transition: all 0.2s;
      display: flex; align-items: center; justify-content: center; gap: 0.5rem; margin-top: 1rem;
    }
    .btn-translate:hover:not(:disabled) { background: #2e2416; transform: translateY(-1px); }
    .btn-translate:disabled { opacity: 0.5; cursor: not-allowed; }
    .spinner { width: 16px; height: 16px; border: 2px solid rgba(250,247,242,0.3); border-top-color: var(--paper); border-radius: 50%; animation: spin 0.7s linear infinite; display: none; }
    .btn-translate.loading .spinner { display: block; }
    .btn-translate.loading .btn-label { opacity: 0.7; }
    .results { display: none; margin-top: 2rem; }
    .results.visible { display: block; animation: fadeUp 0.4s ease; }
    .results-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem; }
    @media (max-width: 600px) { .results-grid { grid-template-columns: 1fr; } }
    .result-card { background: var(--paper); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
    .card-head { padding: 0.7rem 1.2rem; background: var(--parchment); border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 0.5rem; }
    .card-label { font-size: 0.72rem; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
    .card-body { padding: 1.2rem; min-height: 100px; }
    .kannada-text { font-family: 'Noto Serif Kannada', serif; font-size: 1.25rem; line-height: 1.8; }
    .english-text { font-family: 'Playfair Display', serif; font-size: 1.1rem; line-height: 1.7; font-style: italic; }
    .confidence-row { display: flex; align-items: center; justify-content: space-between; padding: 0.75rem 1.2rem; background: var(--parchment); border-radius: 10px; margin-bottom: 1rem; font-size: 0.85rem; }
    .confidence-label { color: var(--muted); }
    .confidence-badge { padding: 3px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 500; letter-spacing: 0.04em; text-transform: uppercase; }
    .conf-high { background: rgba(45,106,79,0.1); color: var(--success); }
    .conf-medium { background: rgba(201,147,58,0.12); color: var(--gold); }
    .conf-low { background: rgba(139,38,53,0.1); color: var(--deep-red); }
    .notes-card { background: rgba(232,137,42,0.05); border: 1px solid rgba(232,137,42,0.2); border-radius: 10px; padding: 1rem 1.2rem; font-size: 0.88rem; color: var(--muted); line-height: 1.6; display: none; }
    .notes-card.visible { display: block; }
    .notes-card strong { color: var(--saffron); font-weight: 500; }
    .error-box { display: none; background: rgba(139,38,53,0.06); border: 1px solid rgba(139,38,53,0.2); border-radius: 10px; padding: 1rem 1.2rem; color: var(--deep-red); font-size: 0.9rem; margin-top: 1rem; }
    .error-box.visible { display: block; animation: fadeUp 0.3s ease; }
    footer { text-align: center; margin-top: 4rem; font-size: 0.78rem; color: var(--border); }
    @keyframes spin { to { transform: rotate(360deg); } }
    @keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
  </style>
</head>
<body>
<div class="page">
  <header>
    <span class="script-accent">ಕನ್ನಡ ಅನುವಾದಕ</span>
    <h1>Kannada <em>Image</em> Translator</h1>
    <p class="subtitle">Upload handwritten or printed Kannada text — get instant English translation</p>
    <div class="divider"></div>
  </header>

  <div class="upload-section">
    <div class="drop-zone" id="dropZone">
      <div class="drop-icon">📜</div>
      <p class="drop-text">Drag & drop your image here, or <strong onclick="document.getElementById('fileInput').click()">browse files</strong></p>
      <p class="drop-formats">PNG · JPG · WebP · GIF · BMP</p>
    </div>
    <input type="file" id="fileInput" accept="image/*">

    <div class="preview-wrap" id="previewWrap">
      <div class="preview-header">
        <span class="preview-filename" id="previewName">—</span>
        <button class="btn-clear" onclick="clearFile()">✕ Remove</button>
      </div>
      <img id="previewImg" src="" alt="Preview">
    </div>

    <button class="btn-translate" id="translateBtn" disabled onclick="doTranslate()">
      <div class="spinner"></div>
      <span class="btn-label">Translate Image</span>
    </button>
    <div class="error-box" id="errorBox"></div>
  </div>

  <div class="results" id="results">
    <div class="confidence-row">
      <span class="confidence-label">Translation confidence</span>
      <span class="confidence-badge" id="confidenceBadge">—</span>
    </div>
    <div class="results-grid">
      <div class="result-card">
        <div class="card-head"><span>🔤</span><span class="card-label">Kannada text</span></div>
        <div class="card-body"><p class="kannada-text" id="kannadaText">—</p></div>
      </div>
      <div class="result-card">
        <div class="card-head"><span>🌐</span><span class="card-label">English translation</span></div>
        <div class="card-body"><p class="english-text" id="englishText">—</p></div>
      </div>
    </div>
    <div class="notes-card" id="notesCard"><strong>Note:</strong> <span id="notesText"></span></div>
  </div>

  <footer>Powered by Groq AI · Free · No credit card needed</footer>
</div>

<script>
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const previewWrap = document.getElementById('previewWrap');
  const previewImg = document.getElementById('previewImg');
  const previewName = document.getElementById('previewName');
  const translateBtn = document.getElementById('translateBtn');
  const results = document.getElementById('results');
  const errorBox = document.getElementById('errorBox');
  let selectedFile = null;

  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault(); dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) loadFile(file);
  });
  dropZone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => { if (fileInput.files[0]) loadFile(fileInput.files[0]); });

  function loadFile(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = e => {
      previewImg.src = e.target.result;
      previewName.textContent = file.name;
      previewWrap.classList.add('visible');
      translateBtn.disabled = false;
      results.classList.remove('visible');
      errorBox.classList.remove('visible');
    };
    reader.readAsDataURL(file);
  }

  function clearFile() {
    selectedFile = null; fileInput.value = '';
    previewWrap.classList.remove('visible');
    translateBtn.disabled = true;
    results.classList.remove('visible');
    errorBox.classList.remove('visible');
  }

  async function doTranslate() {
    if (!selectedFile) return;
    translateBtn.disabled = true;
    translateBtn.classList.add('loading');
    translateBtn.querySelector('.btn-label').textContent = 'Translating…';
    errorBox.classList.remove('visible');
    results.classList.remove('visible');
    try {
      const formData = new FormData();
      formData.append('image', selectedFile);
      const res = await fetch('/translate', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || 'Translation failed');
      document.getElementById('kannadaText').textContent = data.extracted_kannada || '(no text found)';
      document.getElementById('englishText').textContent = data.english_translation || '(no translation)';
      const badge = document.getElementById('confidenceBadge');
      badge.textContent = data.confidence || 'unknown';
      badge.className = 'confidence-badge conf-' + (data.confidence || 'low');
      const notesCard = document.getElementById('notesCard');
      if (data.notes) { document.getElementById('notesText').textContent = data.notes; notesCard.classList.add('visible'); }
      else { notesCard.classList.remove('visible'); }
      results.classList.add('visible');
    } catch (err) {
      errorBox.textContent = '⚠ ' + (err.message || 'An error occurred. Please try again.');
      errorBox.classList.add('visible');
    } finally {
      translateBtn.classList.remove('loading');
      translateBtn.disabled = false;
      translateBtn.querySelector('.btn-label').textContent = 'Translate Image';
    }
  }
</script>
</body>
</html>"""

@app.route('/')
def index():
    return HTML

@app.route('/translate', methods=['POST'])
def translate():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        file = request.files['image']
        if not file.filename or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Use PNG, JPG, WebP, GIF, or BMP.'}), 400
        image_data = file.read()
        mime_type = get_mime_type(secure_filename(file.filename))
        result = translate_kannada_image(image_data, mime_type)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)