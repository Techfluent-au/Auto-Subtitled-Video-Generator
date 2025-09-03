# This file will contain the core application logic for the Auto-Subtitled-Video-Generator.
# It will be used by the Streamlit pages to perform tasks like model loading,
# inference, file processing, and video generation.

import whisper
import streamlit as st
import torch
from pytubefix import YouTube
from pytubefix.cli import on_progress
import ffmpeg
from typing import Iterator
from io import StringIO
import re
from zipfile import ZipFile
import os

from utils import write_vtt, write_srt
from languages import LANGUAGES


@st.cache_resource
def load_whisper_model(size: str):
    """
    Loads a Whisper model from the cache or downloads it if not present.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(size, device=device)
    return model


def _get_subs_as_string(segments: Iterator[dict], format: str, max_line_width: int) -> str:
    """
    Formats transcription segments into a VTT or SRT string.
    """
    segment_stream = StringIO()

    if format == 'vtt':
        write_vtt(segments, file=segment_stream, maxLineWidth=max_line_width)
    elif format == 'srt':
        write_srt(segments, file=segment_stream, maxLineWidth=max_line_width)
    else:
        raise Exception("Unknown format " + format)

    segment_stream.seek(0)
    return segment_stream.read()


def run_inference(model, audio_path: str, task: str):
    """
    Runs the Whisper model inference and returns the transcription result.
    """
    if task == "Transcribe":
        options = dict(task="transcribe", best_of=5)
    elif task == "Translate":
        options = dict(task="translate", best_of=5)
    else:
        raise ValueError("Task not supported")

    results = model.transcribe(audio_path, **options)

    # Generate VTT and SRT content
    results['vtt'] = _get_subs_as_string(results["segments"], "vtt", 80)
    results['srt'] = _get_subs_as_string(results["segments"], "srt", 80)

    return results


def save_transcript_files(results: dict, output_dir: str):
    """
    Saves the transcription results to .txt, .vtt, and .srt files.
    """
    # Split text for better readability in the .txt file
    sentences = re.split("([!?.])", results["text"])
    text_to_save = "".join(sentences)

    with open(os.path.join(output_dir, "transcript.txt"), "w", encoding='utf8') as f:
        f.write(text_to_save)

    with open(os.path.join(output_dir, "transcript.vtt"), "w", encoding='utf8') as f:
        f.write(results['vtt'])

    with open(os.path.join(output_dir, "transcript.srt"), "w", encoding='utf8') as f:
        f.write(results['srt'])


def generate_subtitled_video(video_path: str, audio_path: str, srt_path: str, output_path: str):
    """
    Generates a subtitled video using ffmpeg.
    """
    video_file = ffmpeg.input(video_path)
    audio_file = ffmpeg.input(audio_path)
    ffmpeg.concat(
        video_file.filter("subtitles", srt_path),
        audio_file,
        v=1,
        a=1
    ).output(output_path).run(quiet=True, overwrite_output=True)


def create_zip_archive(directory: str, zip_filename: str):
    """
    Creates a zip archive of the transcript files and the subtitled video.
    """
    with ZipFile(zip_filename, "w") as zipf:
        zipf.write(os.path.join(directory, "transcript.txt"), arcname="transcript.txt")
        zipf.write(os.path.join(directory, "transcript.vtt"), arcname="transcript.vtt")
        zipf.write(os.path.join(directory, "transcript.srt"), arcname="transcript.srt")
        if os.path.exists(os.path.join(directory, "subtitled_video.mp4")):
            zipf.write(os.path.join(directory, "subtitled_video.mp4"), arcname="subtitled_video.mp4")
