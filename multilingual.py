from langdetect import detect
from deep_translator import GoogleTranslator

SUPPORTED_LANGUAGES = {
    'en': 'English',
    'ta': 'Tamil',
    'hi': 'Hindi',
}

def detect_language(text):
    """Detect language of resume text"""
    try:
        lang = detect(text[:500])
        return lang
    except:
        return 'en'

def translate_to_english(text, source_lang):
    """Translate Tamil or Hindi resume to English"""
    try:
        if source_lang == 'en':
            return text
        chunks = [text[i:i+4500] for i in range(0, len(text), 4500)]
        translated_chunks = []
        for chunk in chunks:
            translated = GoogleTranslator(
                source=source_lang,
                target='en'
            ).translate(chunk)
            translated_chunks.append(translated)
        return ' '.join(translated_chunks)
    except Exception as e:
        print(f"Translation error: {e}")
        return text

def process_multilingual_resume(raw_text):
    """
    Full multilingual pipeline:
    1. Detect language
    2. Translate if needed
    3. Return English text + language info
    """
    lang_code = detect_language(raw_text)
    lang_name = SUPPORTED_LANGUAGES.get(lang_code, 'Unknown')

    if lang_code in ['ta', 'hi']:
        english_text = translate_to_english(raw_text, lang_code)
        was_translated = True
    else:
        english_text = raw_text
        was_translated = False

    return {
        "original_text":   raw_text,
        "english_text":    english_text,
        "detected_lang":   lang_name,
        "lang_code":       lang_code,
        "was_translated":  was_translated
    }