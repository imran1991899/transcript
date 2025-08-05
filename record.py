import sounddevice as sd
from scipy.io.wavfile import write
import whisper
import requests
import numpy as np

def record_audio(filename="output.wav", duration=5, fs=44100):
    print("Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    audio_int16 = np.int16(audio * 32767)
    write(filename, fs, audio_int16)
    print(f"Recording finished and saved as {filename}.")
    return filename

def transcribe_audio(filename):
    print("Transcribing audio...")
    model = whisper.load_model("base")
    result = model.transcribe(filename)
    text = result["text"]
    print("Transcribed text:", text)
    return text

def translate_text(text, source_lang="en", target_lang="id"):
    print("Translating text...")
    url = "https://libretranslate.de/translate"
    payload = {
        "q": text,
        "source": source_lang,
        "target": target_lang,
        "format": "text"
    }
    try:
        response = requests.post(url, data=payload)
        translated = response.json()["translatedText"]
        print("Translated text:", translated)
        return translated
    except Exception as e:
        print("Could not translate text:", e)
        return ""

if __name__ == "__main__":
    wav_file = record_audio()
    text = transcribe_audio(wav_file)
    if text:
        translate_text(text)
