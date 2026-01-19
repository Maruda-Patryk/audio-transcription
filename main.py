#!/usr/bin/env python3
"""
Super Transcribe - Advanced audio transcription CLI tool using OpenAI Whisper.
Optimized for macOS Apple Silicon with MPS GPU acceleration.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from pydub import AudioSegment
from pydub.effects import normalize
from pydub.silence import split_on_silence
from tqdm import tqdm

try:
    import whisper

    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    import whisperx

    WHISPERX_AVAILABLE = True
except ImportError:
    WHISPERX_AVAILABLE = False

try:
    from pyannote.audio import Pipeline

    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False

try:
    import ollama

    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    import pyaudio

    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def detect_device() -> str:
    """
    Detect and return the best available device for computation.

    Returns:
        str: Device name ('mps', 'cuda', or 'cpu')
    """
    if torch.backends.mps.is_available():
        logger.info("MPS (Apple Silicon GPU) detected and available")
        return "mps"
    elif torch.cuda.is_available():
        logger.info("CUDA GPU detected and available")
        return "cuda"
    else:
        logger.info("Using CPU (no GPU acceleration available)")
        return "cpu"


def load_config(config_path: str) -> Dict:
    """
    Load configuration from JSON file.

    Args:
        config_path: Path to JSON config file

    Returns:
        dict: Configuration dictionary
    """
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        logger.warning(f"Config file not found: {config_path}")
        return {}
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in config file: {e}")
        return {}


def preprocess_audio(
    input_path: str, remove_silence: bool = True, temp_dir: Optional[str] = None
) -> str:
    """
    Preprocess audio file: normalize to 16kHz mono, optionally remove silence.

    Args:
        input_path: Path to input audio file
        remove_silence: Whether to remove silence segments
        temp_dir: Directory for temporary files

    Returns:
        str: Path to preprocessed audio file
    """
    logger.info(f"Preprocessing audio: {input_path}")

    try:
        # Load audio file
        audio = AudioSegment.from_file(input_path)
        logger.debug(
            f"Original audio: {len(audio)}ms, {audio.frame_rate}Hz, {audio.channels} channels"
        )

        # Normalize to mono
        if audio.channels > 1:
            audio = audio.set_channels(1)
            logger.debug("Converted to mono")

        # Normalize to 16kHz
        if audio.frame_rate != 16000:
            audio = audio.set_frame_rate(16000)
            logger.debug("Resampled to 16kHz")

        # Normalize audio levels
        audio = normalize(audio)
        logger.debug("Audio normalized")

        # Remove silence if requested
        if remove_silence:
            chunks = split_on_silence(
                audio,
                min_silence_len=500,  # 500ms minimum silence
                silence_thresh=-40,  # -40 dBFS threshold
                keep_silence=200,  # Keep 200ms of silence
            )
            if chunks:
                audio = sum(chunks)
                logger.debug(f"Removed silence, new length: {len(audio)}ms")

        # Save to temporary file
        temp_dir = temp_dir or tempfile.gettempdir()
        temp_file = os.path.join(
            temp_dir, f"preprocessed_{os.path.basename(input_path)}.wav"
        )
        audio.export(temp_file, format="wav")
        logger.info(f"Preprocessed audio saved to: {temp_file}")

        return temp_file

    except Exception as e:
        logger.error(f"Error preprocessing audio: {e}")
        raise


def transcribe_audio(
    audio_path: str,
    model_name: str = "large-v3",
    language: Optional[str] = None,
    device: str = "cpu",
    chunk_size: Optional[int] = None,
) -> Dict:
    """
    Transcribe audio using OpenAI Whisper.

    Args:
        audio_path: Path to audio file
        model_name: Whisper model to use
        language: Language code (None for auto-detect)
        device: Device to use ('mps', 'cuda', or 'cpu')
        chunk_size: Chunk size in seconds for long files (None for no chunking)

    Returns:
        dict: Transcription result with segments
    """
    if not WHISPER_AVAILABLE:
        raise ImportError(
            "openai-whisper is not installed. Install it with: pip install openai-whisper"
        )

    logger.info(f"Loading Whisper model: {model_name}")
    model = whisper.load_model(model_name, device=device)

    logger.info(f"Transcribing audio: {audio_path}")

    # For long files, process in chunks
    if chunk_size:
        return transcribe_long_audio(audio_path, model, language, device, chunk_size)

    # Standard transcription
    result = model.transcribe(
        audio_path, language=language if language != "auto" else None, verbose=False
    )

    logger.info("Transcription completed")
    return result


def transcribe_long_audio(
    audio_path: str,
    model: whisper.Whisper,
    language: Optional[str],
    device: str,
    chunk_size: int,
) -> Dict:
    """
    Transcribe long audio files by chunking.

    Args:
        audio_path: Path to audio file
        model: Loaded Whisper model
        language: Language code
        device: Device to use
        chunk_size: Chunk size in seconds

    Returns:
        dict: Merged transcription result
    """
    logger.info(f"Processing long file in {chunk_size}s chunks")

    # Load audio to get duration
    audio = AudioSegment.from_file(audio_path)
    duration_ms = len(audio)
    chunk_size_ms = chunk_size * 1000

    all_segments = []
    total_offset = 0.0

    num_chunks = (duration_ms + chunk_size_ms - 1) // chunk_size_ms

    for i in tqdm(range(num_chunks), desc="Processing chunks"):
        start_ms = i * chunk_size_ms
        end_ms = min((i + 1) * chunk_size_ms, duration_ms)

        # Extract chunk
        chunk = audio[start_ms:end_ms]

        # Save chunk to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_chunk:
            chunk.export(temp_chunk.name, format="wav")
            temp_chunk_path = temp_chunk.name

        try:
            # Transcribe chunk
            chunk_result = model.transcribe(
                temp_chunk_path,
                language=language if language != "auto" else None,
                verbose=False,
            )

            # Adjust timestamps
            for segment in chunk_result.get("segments", []):
                segment["start"] += total_offset
                segment["end"] += total_offset
                all_segments.append(segment)

            total_offset += (end_ms - start_ms) / 1000.0

        finally:
            # Clean up temp chunk file
            if os.path.exists(temp_chunk_path):
                os.unlink(temp_chunk_path)

    # Merge text
    full_text = " ".join([seg.get("text", "").strip() for seg in all_segments])

    return {
        "text": full_text,
        "segments": all_segments,
        "language": chunk_result.get("language", language),
    }


def get_word_timestamps(
    audio_path: str,
    transcription_result: Dict,
    model_name: str = "large-v3",
    device: str = "cpu",
) -> Dict:
    """
    Get word-level timestamps using WhisperX.

    Args:
        audio_path: Path to audio file
        transcription_result: Result from Whisper transcription
        model_name: Whisper model name
        device: Device to use

    Returns:
        dict: Transcription result with word-level timestamps
    """
    if not WHISPERX_AVAILABLE:
        logger.warning("WhisperX not available, skipping word-level timestamps")
        return transcription_result

    logger.info("Extracting word-level timestamps with WhisperX")

    try:
        # Load model
        model = whisperx.load_model(model_name, device, compute_type="float32")

        # Align transcription
        audio = whisperx.load_audio(audio_path)
        result = whisperx.align(
            transcription_result["segments"],
            model,
            audio,
            device,
            return_char_alignments=False,
        )

        logger.info("Word-level timestamps extracted")
        return result

    except Exception as e:
        logger.warning(f"Error getting word timestamps: {e}")
        return transcription_result


def diarize_whisperx(
    audio_path: str, transcription_result: Dict, device: str = "cpu"
) -> Dict:
    """
    Perform speaker diarization using WhisperX.

    Args:
        audio_path: Path to audio file
        transcription_result: Transcription result with segments
        device: Device to use

    Returns:
        dict: Transcription result with speaker labels
    """
    if not WHISPERX_AVAILABLE:
        raise ImportError(
            "WhisperX is not installed. Install it with: pip install git+https://github.com/m-bain/whisperx.git"
        )

    logger.info("Performing speaker diarization with WhisperX")

    try:
        # Load diarization model
        diarize_model = whisperx.DiarizationPipeline(use_auth_token=None, device=device)

        # Load audio
        audio = whisperx.load_audio(audio_path)

        # Perform diarization
        diarize_segments = diarize_model(audio)

        # Assign speakers to segments
        result = whisperx.assign_word_speakers(diarize_segments, transcription_result)

        logger.info("Speaker diarization completed")
        return result

    except Exception as e:
        logger.error(f"Error in WhisperX diarization: {e}")
        raise


def diarize_pyannote(
    audio_path: str, transcription_result: Dict, device: str = "cpu"
) -> Dict:
    """
    Perform speaker diarization using pyannote.audio.

    Args:
        audio_path: Path to audio file
        transcription_result: Transcription result with segments
        device: Device to use

    Returns:
        dict: Transcription result with speaker labels
    """
    if not PYANNOTE_AVAILABLE:
        raise ImportError(
            "pyannote.audio is not installed. Install it with: pip install pyannote.audio"
        )

    logger.info("Performing speaker diarization with pyannote.audio")

    try:
        # Load pipeline (requires authentication token - user should set it)
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=os.getenv("HUGGINGFACE_TOKEN"),
        )

        if device == "mps":
            # MPS not fully supported, use CPU
            pipeline = pipeline.to(torch.device("cpu"))
        else:
            pipeline = pipeline.to(torch.device(device))

        # Perform diarization
        diarization = pipeline(audio_path)

        # Assign speakers to segments
        segments = transcription_result.get("segments", [])
        for segment in segments:
            start = segment["start"]
            end = segment["end"]

            # Find overlapping speaker
            speakers = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                if turn.start <= end and turn.end >= start:
                    overlap_start = max(turn.start, start)
                    overlap_end = min(turn.end, end)
                    overlap_duration = overlap_end - overlap_start
                    speakers.append((speaker, overlap_duration))

            if speakers:
                # Assign most overlapping speaker
                segment["speaker"] = max(speakers, key=lambda x: x[1])[0]

        logger.info("Speaker diarization completed")
        return transcription_result

    except Exception as e:
        logger.error(f"Error in pyannote diarization: {e}")
        raise


def summarize_transcript(transcript_text: str, model: str = "llama3") -> str:
    """
    Summarize transcript using local LLM via Ollama.

    Args:
        transcript_text: Full transcript text
        model: Ollama model name

    Returns:
        str: Summary of the transcript
    """
    if not OLLAMA_AVAILABLE:
        raise ImportError(
            "ollama is not installed. Install it with: pip install ollama"
        )

    logger.info(f"Summarizing transcript using {model}")

    try:
        prompt = f"Please provide a concise summary of the following transcript:\n\n{transcript_text}"

        response = ollama.generate(model=model, prompt=prompt)
        summary = response.get("response", "")

        logger.info("Summary generated")
        return summary

    except Exception as e:
        logger.error(f"Error summarizing transcript: {e}")
        raise


def format_output(
    result: Dict,
    output_format: str,
    output_path: Optional[str] = None,
    include_summary: bool = False,
    summary: Optional[str] = None,
) -> str:
    """
    Format transcription result to specified output format.

    Args:
        result: Transcription result dictionary
        output_format: Output format (txt, srt, vtt, json)
        output_path: Path to output file (None for stdout)
        include_summary: Whether to include summary in output
        summary: Summary text (if available)

    Returns:
        str: Formatted output text
    """
    segments = result.get("segments", [])
    full_text = result.get("text", "")

    if output_format == "txt":
        output = full_text
        if include_summary and summary:
            output = (
                f"SUMMARY:\n{summary}\n\n" + "=" * 50 + "\n\nTRANSCRIPT:\n\n" + output
            )

    elif output_format == "srt":
        output_lines = []
        for i, segment in enumerate(segments, 1):
            start = format_timestamp(segment.get("start", 0), srt=True)
            end = format_timestamp(segment.get("end", 0), srt=True)
            text = segment.get("text", "").strip()
            speaker = segment.get("speaker", "")

            if speaker:
                text = f"[{speaker}] {text}"

            output_lines.append(f"{i}\n{start} --> {end}\n{text}\n")

        output = "\n".join(output_lines)

    elif output_format == "vtt":
        output_lines = ["WEBVTT\n"]
        for segment in segments:
            start = format_timestamp(segment.get("start", 0), vtt=True)
            end = format_timestamp(segment.get("end", 0), vtt=True)
            text = segment.get("text", "").strip()
            speaker = segment.get("speaker", "")

            if speaker:
                text = f"<v {speaker}>{text}</v>"

            output_lines.append(f"{start} --> {end}\n{text}\n")

        output = "\n".join(output_lines)

    elif output_format == "json":
        output_dict = {
            "text": full_text,
            "language": result.get("language", "unknown"),
            "segments": segments,
        }
        if include_summary and summary:
            output_dict["summary"] = summary
        output = json.dumps(output_dict, indent=2, ensure_ascii=False)

    else:
        raise ValueError(f"Unsupported output format: {output_format}")

    # Write to file or return
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(output)
        logger.info(f"Output written to: {output_path}")
    else:
        print(output)

    return output


def format_timestamp(seconds: float, srt: bool = False, vtt: bool = False) -> str:
    """
    Format timestamp in SRT or VTT format.

    Args:
        seconds: Time in seconds
        srt: Format for SRT (comma separator)
        vtt: Format for VTT (dot separator)

    Returns:
        str: Formatted timestamp
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)

    if srt:
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    elif vtt:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    else:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def process_batch(
    input_paths: List[str], args: argparse.Namespace, device: str
) -> None:
    """
    Process multiple audio files in batch.

    Args:
        input_paths: List of input file paths
        args: Parsed command-line arguments
        device: Device to use
    """
    logger.info(f"Processing {len(input_paths)} files in batch mode")

    output_dir = args.output if args.output and os.path.isdir(args.output) else None

    for input_path in tqdm(input_paths, desc="Processing files"):
        try:
            logger.info(f"Processing: {input_path}")

            # Determine output path
            if output_dir:
                base_name = Path(input_path).stem
                output_path = os.path.join(
                    output_dir, f"{base_name}.{args.output_format}"
                )
            elif args.output:
                output_path = args.output
            else:
                base_name = Path(input_path).stem
                output_path = f"{base_name}.{args.output_format}"

            # Process single file
            process_single_file(input_path, args, device, output_path)

        except Exception as e:
            logger.error(f"Error processing {input_path}: {e}")
            continue


def live_transcribe(args: argparse.Namespace, device: str) -> None:
    """
    Live transcription from microphone with 5-second buffer.

    Args:
        args: Parsed command-line arguments
        device: Device to use
    """
    if not PYAUDIO_AVAILABLE:
        raise ImportError(
            "pyaudio is not installed. Install it with: pip install pyaudio"
        )

    logger.info("Starting live transcription mode (5s buffer)")

    # Initialize PyAudio
    p = pyaudio.PyAudio()

    # Audio settings
    chunk = 1024
    sample_rate = 16000
    channels = 1
    format = pyaudio.paInt16
    buffer_duration = 5  # seconds

    try:
        # Open stream
        stream = p.open(
            format=format,
            channels=channels,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk,
        )

        logger.info("Microphone ready. Recording...")

        if not WHISPER_AVAILABLE:
            raise ImportError("openai-whisper is not installed")

        model = whisper.load_model(args.model, device=device)

        frames = []
        frame_count = 0
        total_frames = 0
        frames_per_buffer = int(sample_rate * buffer_duration / chunk)

        try:
            while True:
                data = stream.read(chunk, exception_on_overflow=False)
                frames.append(data)
                frame_count += 1
                total_frames += 1

                # Process every 5 seconds
                if frame_count >= frames_per_buffer:
                    # Convert to numpy array
                    audio_data = np.frombuffer(b"".join(frames), dtype=np.int16)
                    audio_float = audio_data.astype(np.float32) / 32768.0

                    # Transcribe
                    result = model.transcribe(
                        audio_float,
                        language=args.language if args.language != "auto" else None,
                        verbose=False,
                    )

                    # Print result
                    text = result.get("text", "").strip()
                    if text:
                        current_time = total_frames * chunk / sample_rate
                        print(f"[{format_timestamp(current_time)}] {text}")

                    # Reset buffer
                    frames = []
                    frame_count = 0

        except KeyboardInterrupt:
            logger.info("Stopping live transcription...")
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    except Exception as e:
        logger.error(f"Error in live transcription: {e}")
        raise


def process_single_file(
    input_path: str,
    args: argparse.Namespace,
    device: str,
    output_path: Optional[str] = None,
) -> None:
    """
    Process a single audio file through the transcription pipeline.

    Args:
        input_path: Path to input audio file
        args: Parsed command-line arguments
        device: Device to use
        output_path: Path to output file
    """
    temp_files = []

    try:
        # Preprocess audio
        preprocessed_path = preprocess_audio(
            input_path,
            remove_silence=not args.no_silence_removal,
            temp_dir=tempfile.gettempdir(),
        )
        temp_files.append(preprocessed_path)

        # Transcribe
        result = transcribe_audio(
            preprocessed_path,
            model_name=args.model,
            language=args.language if args.language != "auto" else None,
            device=device,
            chunk_size=args.chunk_size,
        )

        # Get word timestamps if needed for SRT/VTT
        if (
            args.output_format in ["srt", "vtt"]
            or args.diarize_whisperx
            or args.diarize_pyannote
        ):
            result = get_word_timestamps(
                preprocessed_path, result, model_name=args.model, device=device
            )

        # Diarization
        if args.diarize_whisperx:
            result = diarize_whisperx(preprocessed_path, result, device=device)
        elif args.diarize_pyannote:
            result = diarize_pyannote(preprocessed_path, result, device=device)

        # Summarization
        summary = None
        if args.summarize:
            summary = summarize_transcript(result.get("text", ""))

        # Format and save output
        format_output(
            result,
            args.output_format,
            output_path=output_path or args.output,
            include_summary=args.summarize,
            summary=summary,
        )

    finally:
        # Cleanup temporary files
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                try:
                    os.unlink(temp_file)
                    logger.debug(f"Cleaned up: {temp_file}")
                except Exception as e:
                    logger.warning(f"Could not delete temp file {temp_file}: {e}")


def main() -> None:
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Super Transcribe - Advanced audio transcription using OpenAI Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Input
    parser.add_argument(
        "input", nargs="?", help="Input audio file path (or directory for batch mode)"
    )

    # Model and language
    parser.add_argument(
        "--model",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        default="large-v3",
        help="Whisper model to use (default: large-v3)",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Language code (pl, en, etc.) or 'auto' for detection (default: auto)",
    )

    # Output
    parser.add_argument(
        "--output-format",
        choices=["txt", "srt", "vtt", "json"],
        default="txt",
        help="Output format (default: txt)",
    )
    parser.add_argument(
        "-o", "--output", help="Output file path (or directory for batch mode)"
    )

    # Features
    parser.add_argument(
        "--diarize-whisperx",
        action="store_true",
        help="Enable speaker diarization using WhisperX",
    )
    parser.add_argument(
        "--diarize-pyannote",
        action="store_true",
        help="Enable speaker diarization using pyannote.audio",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Summarize transcript using local LLM (ollama)",
    )

    # Processing options
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process multiple files (input should be directory)",
    )
    parser.add_argument(
        "--live", action="store_true", help="Live microphone transcription mode"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Chunk size in seconds for long files (default: no chunking)",
    )
    parser.add_argument(
        "--no-silence-removal",
        action="store_true",
        help="Disable silence removal during preprocessing",
    )

    # Configuration
    parser.add_argument("--config", help="Path to JSON configuration file")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # Load config file if provided
    config = {}
    if args.config:
        config = load_config(args.config)
        # Override args with config values (config has lower priority)
        for key, value in config.items():
            if (
                not hasattr(args, key)
                or getattr(args, key) is None
                or getattr(args, key) == argparse.SUPPRESS
            ):
                setattr(args, key, value)

    # Detect device
    device = detect_device()

    # Check for live mode
    if args.live:
        live_transcribe(args, device)
        return

    # Validate input
    if not args.input:
        parser.error("Input file or --live mode is required")

    # Batch processing
    if args.batch or os.path.isdir(args.input):
        input_dir = (
            args.input if os.path.isdir(args.input) else os.path.dirname(args.input)
        )
        input_files = []

        for ext in ["*.mp3", "*.wav", "*.m4a", "*.flac", "*.ogg"]:
            input_files.extend(Path(input_dir).glob(ext))

        if not input_files:
            logger.error(f"No audio files found in {input_dir}")
            sys.exit(1)

        process_batch([str(f) for f in input_files], args, device)
    else:
        # Single file processing
        if not os.path.exists(args.input):
            logger.error(f"Input file not found: {args.input}")
            sys.exit(1)

        process_single_file(args.input, args, device, args.output)


if __name__ == "__main__":
    main()
