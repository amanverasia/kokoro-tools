# Kokoro Voice Tools

Fork of [hexgrad/kokoro](https://github.com/hexgrad/kokoro) with custom voice mixing and chat tools.

## Tools

### Voice Mixer
Advanced voice blending UI with effects, presets, and emotion tags.

```bash
uv run python tools/voice_mixer.py
# Open http://localhost:7860
```

**Features:**
- 13 voice sliders with real-time blending
- Save/load custom presets (~/.kokoro/presets/)
- Emotion tags: `[emotion:whisper]`, `[emotion:excited]`, etc.
- Audio effects: reverb, echo, pitch shift, warmth
- SSML controls: `[pause:0.5]`, `[speed:1.2]`
- Phoneme editor, batch processing, waveform visualization

### Voice Chat Bot
Talk to an AI that speaks back - fully local with Ollama + Whisper + Kokoro.

```bash
# Install Whisper
uv add openai-whisper

# Make sure Ollama is running with a model
ollama serve
ollama pull gemma3:4b-cloud

# Run
uv run python tools/voice_chat.py
# Open http://localhost:7862
```

**Features:**
- Voice & text input modes
- Local speech recognition (Whisper - choose model size)
- Local LLM (Ollama - any model)
- All Kokoro voices + blended presets
- Conversation memory

## Quick Start

```bash
# Clone
git clone https://github.com/amanverasia/kokoro-tools.git
cd kokoro

# Install dependencies (requires Python 3.12)
uv sync --python 3.12

# Run voice mixer
uv run python tools/voice_mixer.py
```

## GPU Acceleration (Mac)

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python tools/voice_mixer.py
```

## Original Kokoro

This fork is based on [Kokoro](https://github.com/hexgrad/kokoro), an inference library for the [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) text-to-speech model.

See the original README for basic usage of the kokoro library.

## License

Apache 2.0 (same as original)
