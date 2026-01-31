# Kokoro Tools

Custom tools built on top of the Kokoro TTS library.

## Voice Mixer

Advanced voice blending UI with effects, presets, and emotion tags.

```bash
uv run python tools/voice_mixer.py
# Open http://localhost:7860
```

**Features:**
- Voice blending with weighted sliders
- Save/load custom presets
- Emotion tags (`[emotion:whisper]`, `[emotion:excited]`, etc.)
- Audio effects (reverb, echo, pitch shift, warmth)
- SSML-like controls (`[pause:0.5]`, `[speed:1.2]`)
- Phoneme editor
- Batch processing
- Waveform visualization

## Voice Chat Bot

Talk to an AI that speaks back - fully local with Ollama + Whisper + Kokoro.

```bash
# Install Whisper
uv add openai-whisper

# Make sure Ollama is running
ollama serve
ollama pull llama3.2

# Run the chat bot
uv run python tools/voice_chat.py
# Open http://localhost:7862
```

**Features:**
- Voice input via microphone
- Text input fallback
- Local speech recognition (Whisper)
- Local LLM (Ollama - any model)
- Natural TTS responses (Kokoro)
- Conversation memory
- Multiple voice presets

## GPU Acceleration

For faster generation on Apple Silicon:
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python tools/voice_mixer.py
```
