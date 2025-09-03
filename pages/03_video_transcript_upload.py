import streamlit as st
from streamlit_lottie import st_lottie
import requests
import tempfile
import os
import base64
import ffmpeg
from zipfile import ZipFile

# Assuming app_logic.py is in the parent directory
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app_logic import generate_subtitled_video

st.set_page_config(page_title="Upload Video + Transcript", page_icon=":movie_camera:", layout="wide")

def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

def display_ui():
    """Displays the user interface."""
    col1, col2 = st.columns([1, 3])
    with col1:
        lottie = load_lottieurl("https://assets6.lottiefiles.com/packages/lf20_cjnxwrkt.json")
        st_lottie(lottie)

    with col2:
        st.write("""
        ## Auto Subtitled Video Generator
        ##### Upload a video file and a transcript (.srt or .vtt) to generate a subtitled video.
        """)

def main():
    display_ui()

    uploaded_video = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov", "mkv"])
    transcript_file = st.file_uploader("Upload Transcript File", type=["srt", "vtt"])

    if st.button("Generate Subtitled Video") and uploaded_video and transcript_file:
        file_ext = os.path.splitext(transcript_file.name)[1]
        if file_ext not in ['.srt', '.vtt']:
            st.error("Please upload a .srt or .vtt file for the transcript.")
            return

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, uploaded_video.name)
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())

            transcript_path = os.path.join(temp_dir, transcript_file.name)
            with open(transcript_path, "wb") as f:
                f.write(transcript_file.getbuffer())

            st.info("Extracting audio...")
            audio_path = os.path.join(temp_dir, "audio.wav")
            ffmpeg.input(video_path).output(audio_path, acodec="pcm_s16le", ac=1, ar="16k").run(overwrite_output=True)

            subtitled_video_path = os.path.join(temp_dir, "subtitled_video.mp4")

            with st.spinner("Generating subtitled video..."):
                generate_subtitled_video(video_path, audio_path, transcript_path, subtitled_video_path)

            col1, col2 = st.columns(2)
            with col1:
                st.video(video_path)
            with col2:
                st.video(subtitled_video_path)

            st.info("Creating zip archive for download...")
            zip_path = os.path.join(temp_dir, "subtitled_video.zip")
            with ZipFile(zip_path, "w") as zipf:
                zipf.write(subtitled_video_path, arcname="subtitled_video.mp4")

            with open(zip_path, "rb") as f:
                data_zip = f.read()
            b64_zip = base64.b64encode(data_zip).decode()
            href = f'<a href="data:file/zip;base64,{b64_zip}" download="subtitled_video.zip">Download Subtitled Video</a>'
            st.markdown(href, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
