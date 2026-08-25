from bhashini_translator import Bhashini

# Initialize with your keys from environment variables
import os
bhashini = Bhashini(
    sourceLanguage='kan',  # Kannada
    targetLanguage='eng'   # English
)

# Set credentials (get from Bhashini dashboard)
os.environ['BHASHINI_USER_ID'] = 'your_user_id'
os.environ['BHASHINI_API_KEY'] = 'your_ulca_api_key'
os.environ['BHASHINI_INFERENCE_KEY'] = 'your_inference_key'

# Translate Kannada text
kannada_text = "ನಮಸ್ಕಾರ"
english_text = bhashini.translate(kannada_text)
print(english_text)  # "Hello"