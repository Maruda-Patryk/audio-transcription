# Super Transcribe

Advanced Python CLI tool for audio transcription using OpenAI Whisper (large-v3), optimized for macOS Apple Silicon with MPS GPU acceleration.

## Features

- **High-Quality Transcription**: Uses OpenAI Whisper models (tiny/base/small/medium/large-v3)
- **Multi-Language Support**: Automatic language detection or manual selection (Polish, English, and more)
- **Audio Preprocessing**: Automatic normalization to 16kHz mono with optional silence removal
- **Word-Level Timestamps**: Export transcripts with precise word timestamps
- **Speaker Diarization**: Identify different speakers using WhisperX or pyannote.audio
- **Transcript Summarization**: Generate summaries using local LLM (Ollama with llama3)
- **Batch Processing**: Process multiple audio files efficiently
- **Live Transcription**: Real-time microphone transcription with 5-second buffer
- **Multiple Output Formats**: Export to TXT, SRT, VTT, or JSON
- **GPU Acceleration**: Automatic MPS (Metal Performance Shaders) detection for Apple Silicon
- **Long File Support**: Automatic chunking for files longer than 30 minutes

## Installation

### Prerequisites

1. **macOS with Apple Silicon** (M1/M2/M3) recommended for GPU acceleration
2. **Homebrew** for installing system dependencies
3. **Python 3.8+**

### Step 1: Install System Dependencies

```bash
# Install FFmpeg (required for audio processing)
brew install ffmpeg

# For pyaudio (microphone support)
brew install portaudio
```

### Step 2: Install Python Package

#### Option A: Development Installation (Recommended)

```bash
# Clone or navigate to the project directory
cd audio-transcription

# Install in development mode
pip install -e .
```

#### Option B: Direct Installation

```bash
pip install -r requirements.txt
```

### Step 3: Additional Setup (Optional)

#### For Speaker Diarization with pyannote.audio

You'll need a Hugging Face token:

```bash
export HUGGINGFACE_TOKEN="your_token_here"
```

Get your token from: https://huggingface.co/settings/tokens

#### For Summarization with Ollama

1. Install Ollama: https://ollama.ai
2. Pull the llama3 model:
   ```bash
   ollama pull llama3
   ```

## Usage

### Basic Transcription

```bash
# Transcribe a single audio file
super_transcribe audio.mp3

# Specify output file
super_transcribe audio.mp3 -o transcript.txt

# Use a specific model
super_transcribe audio.mp3 --model base

# Specify language (Polish example)
super_transcribe audio.mp3 --language pl
```

### Advanced Features

#### Word-Level Timestamps (SRT/VTT)

```bash
# Export as SRT subtitle file
super_transcribe audio.mp3 --output-format srt -o subtitles.srt

# Export as VTT
super_transcribe audio.mp3 --output-format vtt -o subtitles.vtt
```

#### Speaker Diarization

```bash
# Using WhisperX (recommended)
super_transcribe audio.mp3 --diarize-whisperx --output-format srt

# Using pyannote.audio
super_transcribe audio.mp3 --diarize-pyannote --output-format srt
```

#### Transcript Summarization

```bash
# Generate summary using Ollama
super_transcribe audio.mp3 --summarize -o transcript_with_summary.txt
```

#### Batch Processing

```bash
# Process all audio files in a directory
super_transcribe /path/to/audio/files --batch -o /path/to/output/directory

# Process specific files
super_transcribe file1.mp3 file2.wav file3.m4a --batch
```

#### Live Microphone Transcription

```bash
# Start live transcription (5-second buffer)
super_transcribe --live

# With specific model and language
super_transcribe --live --model base --language en
```

#### Long File Handling

```bash
# Process long files in chunks (30 seconds each)
super_transcribe long_audio.mp3 --chunk-size 30
```

### Complete Example

```bash
# Full-featured transcription with diarization, timestamps, and summary
super_transcribe meeting.mp3 \
  --model large-v3 \
  --language auto \
  --diarize-whisperx \
  --summarize \
  --output-format srt \
  -o meeting_transcript.srt
```

## Configuration File

Create a JSON config file to set default options:

```json
{
  "model": "large-v3",
  "language": "auto",
  "output_format": "txt",
  "chunk_size": 30,
  "verbose": false
}
```

Use it with:

```bash
super_transcribe audio.mp3 --config config.json
```

## CLI Options

### Input/Output

- `input`: Input audio file path (or directory for batch mode)
- `-o, --output`: Output file path (or directory for batch mode)
- `--output-format`: Output format (`txt`, `srt`, `vtt`, `json`) - default: `txt`

### Model & Language

- `--model`: Whisper model (`tiny`, `base`, `small`, `medium`, `large-v3`) - default: `large-v3`
- `--language`: Language code (`pl`, `en`, etc.) or `auto` for detection - default: `auto`

### Features

- `--diarize-whisperx`: Enable speaker diarization using WhisperX
- `--diarize-pyannote`: Enable speaker diarization using pyannote.audio
- `--summarize`: Summarize transcript using local LLM (ollama)
- `--batch`: Process multiple files (input should be directory)
- `--live`: Live microphone transcription mode
- `--chunk-size`: Chunk size in seconds for long files
- `--no-silence-removal`: Disable silence removal during preprocessing

### Configuration

- `--config`: Path to JSON configuration file
- `-v, --verbose`: Enable verbose logging

## Performance Benchmarks (macOS)

### Apple Silicon (M1/M2/M3) with MPS

| Model | File Length | MPS Time | CPU Time | Speedup |
|-------|-------------|----------|----------|---------|
| base  | 5 min       | ~15s     | ~45s     | 3x      |
| small | 5 min       | ~30s     | ~90s     | 3x      |
| large-v3 | 5 min    | ~2 min   | ~6 min   | 3x      |

*Benchmarks are approximate and vary based on system load and audio complexity.*

### Tips for Best Performance

1. **Use MPS GPU**: Automatically detected on Apple Silicon
2. **Choose appropriate model**: `base` or `small` for faster processing, `large-v3` for best accuracy
3. **Disable silence removal**: Use `--no-silence-removal` if preprocessing is slow
4. **Batch processing**: Processes files sequentially to manage GPU memory

## Supported Audio Formats

- MP3
- WAV
- M4A
- FLAC
- OGG

## Output Formats

### TXT (Plain Text)
Simple text output of the transcript.

### SRT (SubRip)
Subtitle format with timestamps and optional speaker labels:
```
1
00:00:00,000 --> 00:00:05,000
[SPEAKER_00] Hello, this is a test.

2
00:00:05,000 --> 00:00:10,000
[SPEAKER_01] How are you doing?
```

### VTT (WebVTT)
Web video text tracks format:
```
WEBVTT

00:00:00.000 --> 00:00:05.000
<v SPEAKER_00>Hello, this is a test.</v>

00:00:05.000 --> 00:00:10.000
<v SPEAKER_01>How are you doing?</v>
```

### JSON
Structured format with full metadata:
```json
{
  "text": "Full transcript text...",
  "language": "en",
  "segments": [
    {
      "start": 0.0,
      "end": 5.0,
      "text": "Hello, this is a test.",
      "speaker": "SPEAKER_00"
    }
  ],
  "summary": "Optional summary text..."
}
```

## Troubleshooting

### GPU Not Detected

If MPS is not available:
- Ensure you're on macOS with Apple Silicon (M1/M2/M3)
- Check PyTorch installation: `python -c "import torch; print(torch.backends.mps.is_available())"`
- Reinstall PyTorch if needed: `pip install --upgrade torch torchaudio`

### Audio Format Issues

If you get format errors:
- Ensure FFmpeg is installed: `brew install ffmpeg`
- Check audio file is not corrupted
- Try converting to WAV first

### Microphone Not Working

For live transcription issues:
- Install PortAudio: `brew install portaudio`
- Reinstall pyaudio: `pip install --force-reinstall pyaudio`
- Check microphone permissions in System Settings

### WhisperX Diarization Errors

- Ensure WhisperX is properly installed: `pip install git+https://github.com/m-bain/whisperx.git`
- Check that the model is downloaded (first run downloads automatically)
- For pyannote.audio, ensure `HUGGINGFACE_TOKEN` is set

### Ollama Summarization Not Working

- Ensure Ollama is running: `ollama serve`
- Pull the model: `ollama pull llama3`
- Check connection: `ollama list`

### Memory Issues with Large Files

- Use `--chunk-size` to process in smaller segments
- Use a smaller model (`base` or `small` instead of `large-v3`)
- Close other applications to free up memory

## Dependencies

- `openai-whisper` - Core Whisper transcription
- `whisperx` - Word timestamps and diarization
- `pydub` - Audio preprocessing
- `pyannote.audio` - Alternative diarization
- `torch` / `torchaudio` - GPU acceleration
- `pyaudio` - Microphone input
- `ollama` - Local LLM for summarization
- `tqdm` - Progress bars
- `numpy` - Numerical operations

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- OpenAI for the Whisper model
- WhisperX team for word-level timestamps and diarization
- pyannote.audio for speaker diarization
- Ollama for local LLM inference
