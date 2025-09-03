import streamlit as st
from streamlit_lottie import st_lottie
import requests
import tempfile
import os
import base64
import numpy as np
import ffmpeg
from zipfile import ZipFile

# Assuming app_logic.py is in the parent directory
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app_logic import (
    load_whisper_model,
    run_inference,
    save_transcript_files
)

st.set_page_config(page_title="Upload Audio", page_icon="🔊", layout="wide")

def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

def display_ui():
    """Displays the user interface."""
    col1, col2 = st.columns([1, 3])
    with col1:
        lottie = load_lottieurl("https://assets1.lottiefiles.com/packages/lf20_1xbk4d2v.json")
        st_lottie(lottie)

    with col2:
        st.write("""
        ## Auto Transcriber
        ##### Upload an audio file and get a transcript.
        ###### ➠ Transcribe in the original language or translate to English.
        """)

def main():
    display_ui()

    size = st.selectbox("Select Model Size", ["tiny", "base", "small", "medium", "large-v3"], index=1)
    model = load_whisper_model(size)
    st.write(f"Model is {'multilingual' if model.is_multilingual else 'English-only'} "
             f"and has {sum(np.prod(p.shape) for p in model.parameters()):,} parameters.")

    uploaded_file = st.file_uploader("Upload Audio File", type=["mp3", "wav", "m4a"])
    task = st.selectbox("Select Task", ["Transcribe", "Translate"], index=0)

    button_label = "Generate Transcript"
    if st.button(button_label) and uploaded_file:
        with tempfile.TemporaryDirectory() as temp_dir:
            input_audio_path = os.path.join(temp_dir, uploaded_file.name)
            with open(input_audio_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.audio(input_audio_path)

            st.info("Converting audio file...")
            audio_path_wav = os.path.join(temp_dir, "audio.wav")
            ffmpeg.input(input_audio_path).output(audio_path_wav, acodec="pcm_s16le", ac=1, ar="16k").run(overwrite_output=True)

            st.info("Starting transcription...")
            with st.spinner(f"{task}ing... This may take a moment."):
                results = run_inference(model, audio_path_wav, task)

            st.info("Transcription complete. Saving files...")
            save_transcript_files(results, temp_dir)

            st.info("Creating zip archive for download...")
            zip_path = os.path.join(temp_dir, "transcripts.zip")
            with ZipFile(zip_path, "w") as zipf:
                zipf.write(os.path.join(temp_dir, "transcript.txt"), arcname="transcript.txt")
                zipf.write(os.path.join(temp_dir, "transcript.vtt"), arcname="transcript.vtt")
                zipf.write(os.path.join(temp_dir, "transcript.srt"), arcname="transcript.srt")

            with open(zip_path, "rb") as f:
                data_zip = f.read()
            b64_zip = base64.b64encode(data_zip).decode()
            href = f'<a href="data:file/zip;base64,{b64_zip}" download="transcripts.zip">Download Transcripts</a>'
            st.markdown(href, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
