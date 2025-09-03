import streamlit as st
from streamlit_lottie import st_lottie
import requests
import tempfile
import os
import base64
import numpy as np
from pytubefix import YouTube
from pytubefix.cli import on_progress

from app_logic import (
    load_whisper_model,
    run_inference,
    save_transcript_files,
    generate_subtitled_video,
    create_zip_archive
)

st.set_page_config(page_title="Auto Subtitled Video Generator", page_icon=":movie_camera:", layout="wide")

def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

def display_ui():
    """Displays the user interface."""
    col1, col2 = st.columns([1, 3])
    with col1:
        lottie = load_lottieurl("https://assets8.lottiefiles.com/packages/lf20_jh9gfdye.json")
        st_lottie(lottie)

    with col2:
        st.write("""
        ## Auto Subtitled Video Generator
        ##### Input a YouTube video link and get a video with subtitles.
        ###### ➠ If you want to transcribe the video in its original language, select the task as "Transcribe"
        ###### ➠ If you want to translate the subtitles to English, select the task as "Translate"
        ###### I recommend starting with the base model and then experimenting with the larger models.
        """)

def main():
    display_ui()

    size = st.selectbox("Select Model Size", ["tiny", "base", "small", "medium", "large-v3"], index=1)
    model = load_whisper_model(size)
    st.write(f"Model is {'multilingual' if model.is_multilingual else 'English-only'} "
             f"and has {sum(np.prod(p.shape) for p in model.parameters()):,} parameters.")

    link = st.text_input("YouTube Link", placeholder="Input YouTube link and press enter")
    task = st.selectbox("Select Task", ["Transcribe", "Translate"], index=0)

    button_label = "Transcribe" if task == "Transcribe" else "Translate to English"
    if st.button(button_label) and link:
        with tempfile.TemporaryDirectory() as temp_dir:
            st.info("Downloading video from YouTube...")
            yt = YouTube(link, on_progress_callback=on_progress)
            video_path = yt.streams.get_highest_resolution().download(output_path=temp_dir, filename="youtube_video.mp4")
            audio_path = yt.streams.get_audio_only().download(output_path=temp_dir, filename="audio.mp3", mp3=True)

            st.info("Video downloaded. Starting transcription...")
            with st.spinner(f"{task}ing... This may take a moment."):
                results = run_inference(model, audio_path, task)

            st.info("Transcription complete. Saving files...")
            save_transcript_files(results, temp_dir)

            srt_path = os.path.join(temp_dir, "transcript.srt")
            subtitled_video_path = os.path.join(temp_dir, "subtitled_video.mp4")

            col1, col2 = st.columns(2)
            with col1:
                st.video(video_path)

            with col2:
                with st.spinner("Generating subtitled video..."):
                    generate_subtitled_video(video_path, audio_path, srt_path, subtitled_video_path)
                st.video(subtitled_video_path)
                st.balloons()

            st.info("Creating zip archive for download...")
            zip_path = os.path.join(temp_dir, "transcripts_and_video.zip")
            create_zip_archive(temp_dir, zip_path)

            with open(zip_path, "rb") as f:
                data_zip = f.read()
            b64_zip = base64.b64encode(data_zip).decode()
            href = f'<a href="data:file/zip;base64,{b64_zip}" download="transcripts_and_video.zip">Download Transcripts and Video</a>'
            st.markdown(href, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
