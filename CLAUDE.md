# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Fork of Kokoro TTS with custom voice mixing tools. Kokoro is a lightweight text-to-speech inference library for the Kokoro-82M model (82M parameters).

## Development Commands

```bash
# Install dependencies
uv sync --python 3.12

# Run Voice Mixer
uv run python tools/voice_mixer.py

# Run ASMR Generator
uv run python tools/asmr_generator.py

# Run tests
uv run pytest tests/

# GPU on Mac (MPS)
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python tools/voice_mixer.py
```

## Project Structure

```
kokoro/
├── kokoro/              # Core TTS library (upstream)
│   ├── pipeline.py      # KPipeline - main user-facing API
│   ├── model.py         # KModel - neural network
│   └── ...
├── tools/               # Custom tools (this fork)
│   ├── voice_mixer.py   # Voice blending UI
│   └── asmr_generator.py# ASMR creation tool
├── examples/            # Usage examples
└── tests/               # Test suite
```

## Architecture

**KPipeline** (`kokoro/pipeline.py`): Language-specific G2P and voice management
- `load_voice(name)` - Load/cache voice tensor from HuggingFace
- `load_voice('af_bella,af_nicole')` - Blend voices by averaging tensors

**KModel** (`kokoro/model.py`): Neural network inference
- Input: phonemes string + voice embedding + speed
- Output: 24kHz audio waveform

**Voice Blending**: Voices are 256-dim tensors. Blend by weighted averaging:
```python
blended = voice_a * 0.6 + voice_b * 0.4
```

## Key Patterns

### Voice Combining
```python
pipeline = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')
# Comma-separated = averaged
generator = pipeline(text, voice='af_bella,af_nicole')
```

### Custom Voice Tensor
```python
voice_tensor = torch.load('custom_voice.pt')
generator = pipeline(text, voice=voice_tensor)
```

### SSML-like Tags (in tools)
```
Hello [pause:0.5] world.
[speed:0.8]Slower text.[/speed]
[emotion:whisper]Quiet part.[/emotion]
```

## Tools

### Voice Mixer (tools/voice_mixer.py)
- Port 7860
- 13 voice sliders with real-time blending
- Emotion tags: whisper, excited, sad, happy, angry, seductive, mysterious, confident, nervous, dreamy
- Effects: reverb, echo, pitch, warmth, normalize
- Presets saved to `~/.kokoro/presets/`

### ASMR Generator (tools/asmr_generator.py)
- Port 7861
- 5 whisper presets: soft_whisper, intimate, dreamy, calming, tingly
- Binaural audio with pan/movement
- Ambient sounds: pink/brown/white noise, rain
- Output saved to `~/.kokoro/asmr_output/`

## Available Voices

**American English (a):**
- Female: af_bella, af_nicole, af_heart, af_aoede, af_kore, af_sarah, af_nova, af_sky, af_jessica, af_river
- Male: am_michael, am_fenrir, am_adam

**British English (b):** bf_emma, bf_isabella, bm_george, bm_fable, etc.

## Notes

- Model downloads from `hexgrad/Kokoro-82M` on HuggingFace
- Max phoneme length: 510 characters per chunk
- Sample rate: 24000 Hz
