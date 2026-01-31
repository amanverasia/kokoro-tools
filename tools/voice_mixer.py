"""
Kokoro Voice Mixer - Advanced Browser UI for blending TTS voices

Features:
- Voice blending with weighted sliders
- Save/load custom presets
- Voice preview (A/B testing)
- Generation history with replay
- GPU support (MPS for M-series Macs)
- Batch processing mode
- Phoneme editor
- SSML-like controls ([pause:0.5], [speed:1.2], etc.)
- Audio effects (reverb, pitch shift, normalization)
- Real-time streaming playback
- Waveform visualization

Run with: uv run python voice_mixer.py
Then open http://localhost:7860 in your browser
"""

import gradio as gr
import torch
import numpy as np
import json
import os
import re
import time
from pathlib import Path
from datetime import datetime
from kokoro import KPipeline, KModel
from dataclasses import dataclass, asdict
from typing import Optional, Generator
import tempfile
import wave

# ============================================================================
# Configuration
# ============================================================================

PRESETS_DIR = Path.home() / ".kokoro" / "presets"
PRESETS_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_MAX = 20  # Max items in history
SAMPLE_RATE = 24000

# ============================================================================
# Audio Effects
# ============================================================================

def normalize_audio(audio: np.ndarray, target_db: float = -3.0) -> np.ndarray:
    """Normalize audio to target dB level."""
    if len(audio) == 0:
        return audio

    # Calculate current RMS
    rms = np.sqrt(np.mean(audio ** 2))
    if rms == 0:
        return audio

    # Calculate target RMS from dB
    target_rms = 10 ** (target_db / 20)

    # Scale audio
    return audio * (target_rms / rms)

def apply_reverb(audio: np.ndarray, room_size: float = 0.5, damping: float = 0.5,
                 wet_level: float = 0.3, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply simple reverb effect using comb and allpass filters."""
    if wet_level == 0:
        return audio

    # Simple delay-based reverb
    delays_ms = [29, 37, 43, 53, 67, 79]  # Prime numbers for less metallic sound
    decay = 1.0 - (room_size * 0.5)

    output = audio.copy().astype(np.float64)

    for delay_ms in delays_ms:
        delay_samples = int(delay_ms * sample_rate / 1000 * (1 + room_size))
        if delay_samples >= len(audio):
            continue

        # Create delayed version with decay
        delayed = np.zeros_like(output)
        delayed[delay_samples:] = audio[:-delay_samples] * (decay ** (delay_ms / 30))
        delayed *= damping
        output += delayed

    # Mix wet and dry
    output = (1 - wet_level) * audio + wet_level * output

    # Prevent clipping
    max_val = np.max(np.abs(output))
    if max_val > 1.0:
        output = output / max_val

    return output.astype(np.float32)

def apply_pitch_shift(audio: np.ndarray, semitones: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply pitch shift using resampling (simple method)."""
    if semitones == 0:
        return audio

    # Calculate ratio
    ratio = 2 ** (semitones / 12)

    # Resample
    n_samples = int(len(audio) / ratio)
    indices = np.linspace(0, len(audio) - 1, n_samples)
    shifted = np.interp(indices, np.arange(len(audio)), audio)

    # Resample back to original length to maintain duration
    indices = np.linspace(0, len(shifted) - 1, len(audio))
    result = np.interp(indices, np.arange(len(shifted)), shifted)

    return result.astype(np.float32)

def apply_echo(audio: np.ndarray, delay_ms: float = 200, decay: float = 0.4,
               sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply echo effect."""
    if decay == 0:
        return audio

    delay_samples = int(delay_ms * sample_rate / 1000)
    if delay_samples >= len(audio):
        return audio

    output = audio.copy().astype(np.float64)

    # Add multiple echoes with decreasing amplitude
    for i in range(1, 5):
        offset = delay_samples * i
        if offset >= len(audio):
            break
        echo = np.zeros_like(output)
        echo[offset:] = audio[:-offset] * (decay ** i)
        output += echo

    # Prevent clipping
    max_val = np.max(np.abs(output))
    if max_val > 1.0:
        output = output / max_val

    return output.astype(np.float32)

def apply_low_pass(audio: np.ndarray, cutoff_hz: float = 8000, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply simple low-pass filter for warmth."""
    if cutoff_hz >= sample_rate / 2:
        return audio

    # Simple moving average filter
    # Calculate window size based on cutoff frequency
    window_size = max(2, int(sample_rate / cutoff_hz / 2))

    kernel = np.ones(window_size) / window_size
    filtered = np.convolve(audio, kernel, mode='same')

    return filtered.astype(np.float32)

def apply_effects(audio: np.ndarray, effects_config: dict, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply all enabled effects to audio."""
    result = audio.copy()

    # Apply effects in order
    if effects_config.get('pitch_shift', 0) != 0:
        result = apply_pitch_shift(result, effects_config['pitch_shift'], sample_rate)

    if effects_config.get('low_pass', 0) > 0:
        cutoff = 2000 + (effects_config['low_pass'] * 6000)  # 2000-8000 Hz
        result = apply_low_pass(result, cutoff, sample_rate)

    if effects_config.get('echo', 0) > 0:
        result = apply_echo(result, delay_ms=200, decay=effects_config['echo'] * 0.6, sample_rate=sample_rate)

    if effects_config.get('reverb', 0) > 0:
        result = apply_reverb(result, room_size=0.5, damping=0.5,
                             wet_level=effects_config['reverb'] * 0.5, sample_rate=sample_rate)

    if effects_config.get('normalize', False):
        result = normalize_audio(result, target_db=-3.0)

    return result

# ============================================================================
# Waveform Visualization
# ============================================================================

def create_waveform_image(audio: np.ndarray, width: int = 800, height: int = 200) -> np.ndarray:
    """Create a waveform visualization as an image array."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from io import BytesIO
    from PIL import Image

    fig, ax = plt.subplots(figsize=(width/100, height/100), dpi=100)
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    # Downsample for visualization
    samples_per_pixel = max(1, len(audio) // width)
    downsampled = audio[::samples_per_pixel][:width]

    # Create x axis
    x = np.arange(len(downsampled))

    # Plot waveform
    ax.fill_between(x, downsampled, alpha=0.7, color='#00d9ff')
    ax.plot(x, downsampled, color='#00d9ff', linewidth=0.5)

    # Mirror for visual effect
    ax.fill_between(x, -np.abs(downsampled), alpha=0.3, color='#ff6b6b')

    ax.set_xlim(0, len(downsampled))
    ax.set_ylim(-1.1, 1.1)
    ax.axis('off')

    plt.tight_layout(pad=0)

    # Convert to image array
    buf = BytesIO()
    plt.savefig(buf, format='png', facecolor='#1a1a2e', edgecolor='none', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    plt.close(fig)

    img = Image.open(buf)
    return np.array(img)

# ============================================================================
# Device Setup
# ============================================================================

def get_device(use_gpu: bool = False) -> str:
    """Get the appropriate device."""
    if use_gpu:
        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
                return 'mps'
            else:
                print("⚠️  MPS available but PYTORCH_ENABLE_MPS_FALLBACK not set")
                print("   Restart with: PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python voice_mixer.py")
    return 'cpu'

# Check GPU availability
MPS_AVAILABLE = torch.backends.mps.is_available()
CUDA_AVAILABLE = torch.cuda.is_available()
MPS_ENABLED = os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1'

DEVICE = get_device(use_gpu=(MPS_ENABLED and MPS_AVAILABLE) or CUDA_AVAILABLE)
print(f"🖥️  Device: {DEVICE}")
if MPS_AVAILABLE and not MPS_ENABLED:
    print("💡 Tip: Enable GPU with: PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python voice_mixer.py")

# ============================================================================
# Model Initialization
# ============================================================================

model = None
pipeline = None

def init_model(device: str = DEVICE):
    """Initialize or reinitialize model on specified device."""
    global model, pipeline
    print(f"🔄 Loading model on {device}...")
    model = KModel(repo_id='hexgrad/Kokoro-82M').to(device).eval()
    pipeline = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M', model=model)
    print("✅ Model loaded")
    return device

init_model(DEVICE)

# ============================================================================
# Voice Definitions
# ============================================================================

VOICES = {
    'af_bella': {'name': '🔥 Bella', 'desc': 'warm, sultry', 'gender': 'F'},
    'af_nicole': {'name': '🎧 Nicole', 'desc': 'soft, whisper', 'gender': 'F'},
    'af_heart': {'name': '❤️ Heart', 'desc': 'clear, expressive', 'gender': 'F'},
    'af_aoede': {'name': '🎵 Aoede', 'desc': 'melodic', 'gender': 'F'},
    'af_kore': {'name': '🌙 Kore', 'desc': 'gentle', 'gender': 'F'},
    'af_sarah': {'name': '💼 Sarah', 'desc': 'professional', 'gender': 'F'},
    'af_nova': {'name': '✨ Nova', 'desc': 'bright', 'gender': 'F'},
    'af_sky': {'name': '☁️ Sky', 'desc': 'airy', 'gender': 'F'},
    'af_jessica': {'name': '🎭 Jessica', 'desc': 'dramatic', 'gender': 'F'},
    'af_river': {'name': '🌊 River', 'desc': 'flowing', 'gender': 'F'},
    'am_michael': {'name': '🎤 Michael', 'desc': 'deep', 'gender': 'M'},
    'am_fenrir': {'name': '🐺 Fenrir', 'desc': 'powerful', 'gender': 'M'},
    'am_adam': {'name': '👔 Adam', 'desc': 'neutral', 'gender': 'M'},
}

VOICE_KEYS = list(VOICES.keys())

# ============================================================================
# Built-in Presets
# ============================================================================

BUILTIN_PRESETS = {
    '🔥 Sultry Whisper': {'af_bella': 0.6, 'af_nicole': 0.4},
    '💋 Hot & Breathy': {'af_bella': 0.5, 'af_nicole': 0.3, 'af_kore': 0.2},
    '🌙 Late Night': {'af_nicole': 0.7, 'af_kore': 0.3},
    '✨ Bright & Warm': {'af_heart': 0.5, 'af_bella': 0.3, 'af_nova': 0.2},
    '🎭 Dramatic Reading': {'af_jessica': 0.6, 'af_bella': 0.4},
    '☁️ Soft & Airy': {'af_sky': 0.5, 'af_nicole': 0.3, 'af_kore': 0.2},
    '🌊 Smooth Flow': {'af_river': 0.5, 'af_heart': 0.5},
}

# ============================================================================
# Voice Cache & Blending
# ============================================================================

voice_cache = {}

def load_voice_tensor(voice_name: str) -> torch.Tensor:
    """Load and cache a voice tensor."""
    if voice_name not in voice_cache:
        voice_cache[voice_name] = pipeline.load_single_voice(voice_name)
    return voice_cache[voice_name]

def blend_voices(voice_weights: dict, device: str = None) -> torch.Tensor:
    """Blend multiple voices with given weights."""
    device = device or DEVICE
    if not voice_weights:
        return load_voice_tensor('af_heart').to(device)

    total = sum(voice_weights.values())
    if total == 0:
        return load_voice_tensor('af_heart').to(device)

    normalized = {k: v/total for k, v in voice_weights.items() if v > 0}

    blended = None
    for voice, weight in normalized.items():
        tensor = load_voice_tensor(voice).to(device)
        if blended is None:
            blended = tensor * weight
        else:
            blended = blended + tensor * weight

    return blended

def get_voice_weights_from_sliders(*slider_values) -> dict:
    """Convert slider values to voice weights dict."""
    return {k: v for k, v in zip(VOICE_KEYS, slider_values) if v > 0}

# ============================================================================
# Preset Management
# ============================================================================

def get_saved_presets() -> dict:
    """Load all saved presets from disk."""
    presets = {}
    for f in PRESETS_DIR.glob("*.json"):
        try:
            with open(f, 'r') as fp:
                presets[f.stem] = json.load(fp)
        except:
            pass
    return presets

def save_preset(name: str, weights: dict) -> str:
    """Save a preset to disk."""
    if not name.strip():
        return "❌ Please enter a preset name"

    filepath = PRESETS_DIR / f"{name}.json"
    with open(filepath, 'w') as f:
        json.dump(weights, f, indent=2)
    return f"✅ Saved preset: {name}"

def delete_preset(name: str) -> str:
    """Delete a preset from disk."""
    filepath = PRESETS_DIR / f"{name}.json"
    if filepath.exists():
        filepath.unlink()
        return f"🗑️ Deleted preset: {name}"
    return f"❌ Preset not found: {name}"

def get_all_presets() -> list:
    """Get list of all preset names (builtin + saved)."""
    saved = list(get_saved_presets().keys())
    builtin = list(BUILTIN_PRESETS.keys())
    return ["Custom"] + builtin + [f"💾 {s}" for s in saved]

def load_preset(preset_name: str) -> list:
    """Load preset and return slider values."""
    weights = {}

    if preset_name == "Custom":
        return [gr.update() for _ in VOICE_KEYS]
    elif preset_name.startswith("💾 "):
        name = preset_name[2:].strip()
        saved = get_saved_presets()
        weights = saved.get(name, {})
    else:
        weights = BUILTIN_PRESETS.get(preset_name, {})

    return [weights.get(k, 0) for k in VOICE_KEYS]

# ============================================================================
# SSML-like Parsing with Emotion Support
# ============================================================================

# Emotion presets: voice mix adjustments + effects + speed modifier
EMOTION_PRESETS = {
    'whisper': {
        'voice_blend': {'af_nicole': 0.7, 'af_kore': 0.3},
        'effects': {'reverb': 0.2, 'warmth': 0.3},
        'speed_mod': 0.85,
        'pitch_mod': -1,
    },
    'excited': {
        'voice_blend': {'af_heart': 0.5, 'af_nova': 0.3, 'af_bella': 0.2},
        'effects': {'reverb': 0.1},
        'speed_mod': 1.15,
        'pitch_mod': 2,
    },
    'sad': {
        'voice_blend': {'af_kore': 0.5, 'af_river': 0.3, 'af_nicole': 0.2},
        'effects': {'reverb': 0.3, 'warmth': 0.2},
        'speed_mod': 0.8,
        'pitch_mod': -2,
    },
    'happy': {
        'voice_blend': {'af_heart': 0.4, 'af_bella': 0.3, 'af_nova': 0.3},
        'effects': {},
        'speed_mod': 1.1,
        'pitch_mod': 1,
    },
    'angry': {
        'voice_blend': {'af_jessica': 0.5, 'am_fenrir': 0.3, 'af_bella': 0.2},
        'effects': {'echo': 0.1},
        'speed_mod': 1.05,
        'pitch_mod': 0,
    },
    'seductive': {
        'voice_blend': {'af_bella': 0.5, 'af_nicole': 0.3, 'af_kore': 0.2},
        'effects': {'reverb': 0.15, 'warmth': 0.4},
        'speed_mod': 0.9,
        'pitch_mod': -1,
    },
    'mysterious': {
        'voice_blend': {'af_kore': 0.4, 'af_nicole': 0.3, 'af_sky': 0.3},
        'effects': {'reverb': 0.4, 'echo': 0.2},
        'speed_mod': 0.85,
        'pitch_mod': -2,
    },
    'confident': {
        'voice_blend': {'af_sarah': 0.4, 'af_bella': 0.3, 'af_heart': 0.3},
        'effects': {},
        'speed_mod': 1.0,
        'pitch_mod': 0,
    },
    'nervous': {
        'voice_blend': {'af_sky': 0.4, 'af_nicole': 0.3, 'af_kore': 0.3},
        'effects': {'reverb': 0.1},
        'speed_mod': 1.1,
        'pitch_mod': 1,
    },
    'dreamy': {
        'voice_blend': {'af_aoede': 0.4, 'af_sky': 0.3, 'af_kore': 0.3},
        'effects': {'reverb': 0.5, 'warmth': 0.3},
        'speed_mod': 0.85,
        'pitch_mod': 0,
    },
}

@dataclass
class TextSegment:
    text: str
    speed: float = 1.0
    pause_before: float = 0.0
    emotion: Optional[str] = None
    pitch_mod: float = 0.0
    effects_override: Optional[dict] = None
    voice_override: Optional[dict] = None

def parse_ssml(text: str, base_speed: float = 1.0) -> list[TextSegment]:
    """
    Parse SSML-like tags in text.

    Supported tags:
    - [pause:0.5] - Insert pause (seconds)
    - [speed:1.2] - Change speed for following text
    - [/speed] - Reset speed to base
    - [emotion:whisper] - Apply emotion preset
    - [/emotion] - Reset to default emotion

    Available emotions: whisper, excited, sad, happy, angry, seductive,
                       mysterious, confident, nervous, dreamy

    Example: "Hello [pause:0.5] world. [emotion:whisper]This is a secret.[/emotion] Normal again."
    """
    segments = []
    current_speed = base_speed
    current_emotion = None
    current_pitch = 0.0
    current_effects = None
    current_voice = None

    # Extended pattern to include emotion tags
    pattern = r'\[pause:([\d.]+)\]|\[speed:([\d.]+)\]|\[/speed\]|\[emotion:(\w+)\]|\[/emotion\]'

    last_end = 0
    pending_pause = 0.0

    for match in re.finditer(pattern, text):
        before_text = text[last_end:match.start()].strip()
        if before_text:
            segments.append(TextSegment(
                text=before_text,
                speed=current_speed,
                pause_before=pending_pause,
                emotion=current_emotion,
                pitch_mod=current_pitch,
                effects_override=current_effects,
                voice_override=current_voice,
            ))
            pending_pause = 0.0

        if match.group(1):  # pause tag
            pending_pause = float(match.group(1))
        elif match.group(2):  # speed tag
            current_speed = float(match.group(2))
        elif match.group(3):  # emotion tag
            emotion_name = match.group(3).lower()
            if emotion_name in EMOTION_PRESETS:
                preset = EMOTION_PRESETS[emotion_name]
                current_emotion = emotion_name
                current_speed = base_speed * preset.get('speed_mod', 1.0)
                current_pitch = preset.get('pitch_mod', 0)
                current_effects = preset.get('effects', {})
                current_voice = preset.get('voice_blend', {})
        elif match.group(0) == '[/speed]':  # /speed tag
            current_speed = base_speed
        elif match.group(0) == '[/emotion]':  # /emotion tag
            current_emotion = None
            current_speed = base_speed
            current_pitch = 0.0
            current_effects = None
            current_voice = None

        last_end = match.end()

    remaining = text[last_end:].strip()
    if remaining:
        segments.append(TextSegment(
            text=remaining,
            speed=current_speed,
            pause_before=pending_pause,
            emotion=current_emotion,
            pitch_mod=current_pitch,
            effects_override=current_effects,
            voice_override=current_voice,
        ))

    if not segments:
        segments.append(TextSegment(text=text.strip(), speed=base_speed))

    return segments

# ============================================================================
# History Management
# ============================================================================

@dataclass
class HistoryItem:
    timestamp: str
    text: str
    phonemes: str
    voice_weights: dict
    speed: float
    audio: tuple  # (sample_rate, numpy_array)

history: list[HistoryItem] = []

def add_to_history(text: str, phonemes: str, weights: dict, speed: float, audio: tuple):
    """Add item to history."""
    global history
    item = HistoryItem(
        timestamp=datetime.now().strftime("%H:%M:%S"),
        text=text[:50] + "..." if len(text) > 50 else text,
        phonemes=phonemes,
        voice_weights=weights,
        speed=speed,
        audio=audio
    )
    history.insert(0, item)
    if len(history) > HISTORY_MAX:
        history = history[:HISTORY_MAX]

def get_history_choices() -> list:
    """Get history as dropdown choices."""
    return [f"[{h.timestamp}] {h.text}" for h in history]

def replay_history(index: int) -> tuple:
    """Replay a history item."""
    if 0 <= index < len(history):
        h = history[index]
        return h.audio, h.phonemes
    return None, ""

# ============================================================================
# Audio Generation
# ============================================================================

def generate_audio(text: str, speed: float,
                   reverb: float, echo: float, pitch: float, warmth: float, do_normalize: bool,
                   *slider_values) -> tuple:
    """Generate audio with blended voice, SSML support, emotions, and effects."""
    if not text.strip():
        return None, "Please enter some text", "", None

    base_weights = get_voice_weights_from_sliders(*slider_values)
    if not base_weights:
        return None, "Please select at least one voice", "", None

    segments = parse_ssml(text, speed)

    audio_chunks = []
    all_phonemes = []
    emotions_used = set()

    for seg in segments:
        # Add pause if needed
        if seg.pause_before > 0:
            pause_samples = int(seg.pause_before * SAMPLE_RATE)
            audio_chunks.append(np.zeros(pause_samples, dtype=np.float32))

        # Use emotion voice override if present, otherwise use base weights
        if seg.voice_override:
            segment_voice = blend_voices(seg.voice_override)
            emotions_used.add(seg.emotion)
        else:
            segment_voice = blend_voices(base_weights)

        # Generate audio for this segment
        for result in pipeline(seg.text, voice=segment_voice, speed=seg.speed):
            if result.audio is not None:
                chunk = result.audio.cpu().numpy()

                # Apply segment-specific effects if emotion has overrides
                if seg.effects_override or seg.pitch_mod != 0:
                    seg_effects = {
                        'reverb': seg.effects_override.get('reverb', 0) if seg.effects_override else 0,
                        'echo': seg.effects_override.get('echo', 0) if seg.effects_override else 0,
                        'pitch_shift': seg.pitch_mod,
                        'low_pass': seg.effects_override.get('warmth', 0) if seg.effects_override else 0,
                        'normalize': False  # Will normalize at the end
                    }
                    chunk = apply_effects(chunk, seg_effects)

                audio_chunks.append(chunk)
            all_phonemes.append(result.phonemes)

    if not audio_chunks:
        return None, "No audio generated", "", None

    full_audio = np.concatenate(audio_chunks)

    # Apply global effects (these stack on top of emotion effects)
    effects_config = {
        'reverb': reverb,
        'echo': echo,
        'pitch_shift': pitch,
        'low_pass': warmth,
        'normalize': do_normalize
    }
    full_audio = apply_effects(full_audio, effects_config)

    # Build info
    blend_str = " + ".join([f"{VOICES[k]['name']}:{v:.0%}" for k, v in base_weights.items()])
    if emotions_used:
        blend_str += f" | Emotions: {', '.join(emotions_used)}"
    phonemes_str = " | ".join(all_phonemes)

    audio_tuple = (SAMPLE_RATE, full_audio)
    add_to_history(text, phonemes_str, base_weights, speed, audio_tuple)

    # Create waveform
    try:
        waveform = create_waveform_image(full_audio)
    except Exception as e:
        print(f"Waveform error: {e}")
        waveform = None

    return audio_tuple, f"Blend: {blend_str}", phonemes_str, waveform

def generate_streaming(text: str, speed: float,
                       reverb: float, echo: float, pitch: float, warmth: float, do_normalize: bool,
                       *slider_values) -> Generator:
    """Generate audio with streaming playback and emotion support."""
    if not text.strip():
        return

    base_weights = get_voice_weights_from_sliders(*slider_values)
    if not base_weights:
        return

    segments = parse_ssml(text, speed)

    global_effects = {
        'reverb': reverb,
        'echo': echo,
        'pitch_shift': pitch,
        'low_pass': warmth,
        'normalize': do_normalize
    }

    for seg in segments:
        # Add pause if needed
        if seg.pause_before > 0:
            pause_samples = int(seg.pause_before * SAMPLE_RATE)
            pause_audio = np.zeros(pause_samples, dtype=np.float32)
            yield (SAMPLE_RATE, pause_audio)

        # Use emotion voice override if present
        if seg.voice_override:
            segment_voice = blend_voices(seg.voice_override)
        else:
            segment_voice = blend_voices(base_weights)

        # Generate and stream audio for this segment
        for result in pipeline(seg.text, voice=segment_voice, speed=seg.speed):
            if result.audio is not None:
                chunk = result.audio.cpu().numpy()

                # Apply segment-specific effects first
                if seg.effects_override or seg.pitch_mod != 0:
                    seg_effects = {
                        'reverb': seg.effects_override.get('reverb', 0) if seg.effects_override else 0,
                        'echo': seg.effects_override.get('echo', 0) if seg.effects_override else 0,
                        'pitch_shift': seg.pitch_mod,
                        'low_pass': seg.effects_override.get('warmth', 0) if seg.effects_override else 0,
                        'normalize': False
                    }
                    chunk = apply_effects(chunk, seg_effects)

                # Then apply global effects
                chunk = apply_effects(chunk, global_effects)
                yield (SAMPLE_RATE, chunk)

def preview_voice(voice_key: str) -> tuple:
    """Generate a quick preview of a single voice."""
    preview_text = "Hello, this is how I sound."
    voice_tensor = load_voice_tensor(voice_key).to(DEVICE)

    audio_chunks = []
    for result in pipeline(preview_text, voice=voice_tensor, speed=1.0):
        if result.audio is not None:
            audio_chunks.append(result.audio.cpu().numpy())

    if audio_chunks:
        return (SAMPLE_RATE, np.concatenate(audio_chunks))
    return None

def get_phonemes(text: str) -> str:
    """Get phonemes for text without generating audio."""
    if not text.strip():
        return ""

    phonemes = []
    for result in pipeline(text, voice='af_heart', speed=1.0):
        phonemes.append(result.phonemes)

    return " | ".join(phonemes)

def generate_from_phonemes(phonemes: str, speed: float,
                           reverb: float, echo: float, pitch: float, warmth: float, do_normalize: bool,
                           *slider_values) -> tuple:
    """Generate audio directly from edited phonemes."""
    if not phonemes.strip():
        return None, "Please enter phonemes", None

    weights = get_voice_weights_from_sliders(*slider_values)
    if not weights:
        return None, "Please select at least one voice", None

    blended_voice = blend_voices(weights)

    segments = [p.strip() for p in phonemes.split("|") if p.strip()]
    audio_chunks = []

    for seg in segments:
        if len(seg) > 510:
            seg = seg[:510]

        for result in pipeline.generate_from_tokens(tokens=seg, voice=blended_voice, speed=speed):
            if result.audio is not None:
                audio_chunks.append(result.audio.cpu().numpy())

    if not audio_chunks:
        return None, "No audio generated", None

    full_audio = np.concatenate(audio_chunks)

    # Apply effects
    effects_config = {
        'reverb': reverb,
        'echo': echo,
        'pitch_shift': pitch,
        'low_pass': warmth,
        'normalize': do_normalize
    }
    full_audio = apply_effects(full_audio, effects_config)

    # Create waveform
    try:
        waveform = create_waveform_image(full_audio)
    except:
        waveform = None

    return (SAMPLE_RATE, full_audio), "Generated from phonemes", waveform

# ============================================================================
# Batch Processing
# ============================================================================

def batch_generate(texts: str, speed: float,
                   reverb: float, echo: float, pitch: float, warmth: float, do_normalize: bool,
                   *slider_values) -> list:
    """Generate audio for multiple lines of text."""
    weights = get_voice_weights_from_sliders(*slider_values)
    if not weights:
        return []

    blended_voice = blend_voices(weights)
    lines = [l.strip() for l in texts.strip().split('\n') if l.strip()]

    effects_config = {
        'reverb': reverb,
        'echo': echo,
        'pitch_shift': pitch,
        'low_pass': warmth,
        'normalize': do_normalize
    }

    results = []
    for i, line in enumerate(lines):
        audio_chunks = []
        for result in pipeline(line, voice=blended_voice, speed=speed):
            if result.audio is not None:
                audio_chunks.append(result.audio.cpu().numpy())

        if audio_chunks:
            full_audio = np.concatenate(audio_chunks)
            full_audio = apply_effects(full_audio, effects_config)

            # Save to temp file
            temp_path = tempfile.mktemp(suffix='.wav')
            with wave.open(temp_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                audio_int16 = (full_audio * 32767).astype(np.int16)
                wf.writeframes(audio_int16.tobytes())

            results.append(temp_path)

    return results

# ============================================================================
# GPU Management
# ============================================================================

def toggle_gpu(enable: bool) -> str:
    """Toggle GPU usage."""
    global DEVICE

    if enable:
        if CUDA_AVAILABLE:
            DEVICE = 'cuda'
        elif MPS_AVAILABLE and MPS_ENABLED:
            DEVICE = 'mps'
        else:
            return "❌ No GPU available. For MPS, restart with PYTORCH_ENABLE_MPS_FALLBACK=1"
    else:
        DEVICE = 'cpu'

    init_model(DEVICE)
    return f"✅ Switched to {DEVICE.upper()}"

# ============================================================================
# UI Building
# ============================================================================

def create_voice_slider(voice_key: str, default: float = 0) -> gr.Slider:
    """Create a slider for a voice."""
    v = VOICES[voice_key]
    return gr.Slider(
        minimum=0, maximum=1, value=default, step=0.1,
        label=f"{v['name']} ({v['desc']})"
    )

# Build the Gradio app
with gr.Blocks(title="Kokoro Voice Mixer", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 🎛️ Kokoro Voice Mixer")
    gr.Markdown("*Blend voices, add effects, edit phonemes, and more*")

    # State for history selection
    history_index = gr.State(value=-1)

    with gr.Tabs():
        # ====================================================================
        # Main Generation Tab
        # ====================================================================
        with gr.Tab("🎙️ Generate"):
            with gr.Row():
                with gr.Column(scale=1):
                    text_input = gr.Textbox(
                        label="Text to speak",
                        placeholder="Enter text... Use [pause:0.5] for pauses, [emotion:whisper]text[/emotion] for emotions",
                        lines=4,
                        value="Hey there, how are you doing today? [emotion:whisper]I have something to tell you.[/emotion] [pause:0.3] [emotion:excited]It's really amazing news![/emotion]"
                    )

                    with gr.Row():
                        preset_dropdown = gr.Dropdown(
                            choices=get_all_presets(),
                            value='🔥 Sultry Whisper',
                            label="Preset",
                            scale=2
                        )
                        refresh_presets_btn = gr.Button("🔄", scale=0, min_width=50)

                    speed_slider = gr.Slider(
                        minimum=0.5, maximum=2.0, value=1.0, step=0.1,
                        label="Speed"
                    )

                    with gr.Row():
                        generate_btn = gr.Button("🎙️ Generate", variant="primary", scale=2)
                        stream_btn = gr.Button("▶️ Stream", variant="secondary", scale=1)
                        get_phonemes_btn = gr.Button("📝 Phonemes", scale=1)

                    # SSML Help
                    with gr.Accordion("💡 SSML Tags Help", open=False):
                        gr.Markdown("""
                        **Timing tags:**
                        - `[pause:0.5]` - Insert a pause (in seconds)
                        - `[speed:1.2]` - Change speed for following text
                        - `[/speed]` - Reset to base speed

                        **Emotion tags:** (automatically adjusts voice, speed, pitch, and effects)
                        - `[emotion:whisper]` - Soft, intimate whisper
                        - `[emotion:excited]` - Energetic and upbeat
                        - `[emotion:sad]` - Melancholic and slow
                        - `[emotion:happy]` - Cheerful and bright
                        - `[emotion:angry]` - Intense and forceful
                        - `[emotion:seductive]` - Warm and alluring
                        - `[emotion:mysterious]` - Enigmatic with reverb
                        - `[emotion:confident]` - Assured and clear
                        - `[emotion:nervous]` - Slightly faster, higher pitch
                        - `[emotion:dreamy]` - Ethereal and floaty
                        - `[/emotion]` - Reset to default

                        **Examples:**
                        ```
                        Hello [pause:0.5] world.
                        [emotion:whisper]I have a secret to tell you.[/emotion]
                        [emotion:excited]This is amazing news![/emotion] Back to normal.
                        ```
                        """)

                with gr.Column(scale=1):
                    audio_output = gr.Audio(label="Generated Audio", interactive=False)
                    stream_output = gr.Audio(label="Streaming Audio", interactive=False, streaming=True, visible=False)
                    waveform_output = gr.Image(label="Waveform", height=150)
                    info_output = gr.Textbox(label="Info", interactive=False, lines=1)
                    phonemes_output = gr.Textbox(label="Phonemes", interactive=False, lines=2)

            # Audio Effects
            with gr.Accordion("🎛️ Audio Effects", open=False):
                with gr.Row():
                    reverb_slider = gr.Slider(0, 1, 0, step=0.1, label="🔊 Reverb")
                    echo_slider = gr.Slider(0, 1, 0, step=0.1, label="🔁 Echo")
                    pitch_slider = gr.Slider(-12, 12, 0, step=1, label="🎵 Pitch (semitones)")
                    warmth_slider = gr.Slider(0, 1, 0, step=0.1, label="🌡️ Warmth (low-pass)")
                    normalize_check = gr.Checkbox(label="📊 Normalize", value=True)

            # Voice Sliders
            gr.Markdown("### 🎚️ Voice Mix")

            sliders = []
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Female Voices**")
                    for k in VOICE_KEYS[:5]:
                        default = 0.6 if k == 'af_bella' else (0.4 if k == 'af_nicole' else 0)
                        sliders.append(create_voice_slider(k, default))

                with gr.Column():
                    gr.Markdown("**More Female**")
                    for k in VOICE_KEYS[5:10]:
                        sliders.append(create_voice_slider(k))

                with gr.Column():
                    gr.Markdown("**Male Voices**")
                    for k in VOICE_KEYS[10:]:
                        sliders.append(create_voice_slider(k))

            with gr.Row():
                reset_btn = gr.Button("🔄 Reset Sliders")

        # ====================================================================
        # Phoneme Editor Tab
        # ====================================================================
        with gr.Tab("📝 Phoneme Editor"):
            gr.Markdown("Edit phonemes directly for fine-grained control over pronunciation.")

            with gr.Row():
                with gr.Column():
                    phoneme_text_input = gr.Textbox(
                        label="Original Text",
                        placeholder="Enter text to convert to phonemes...",
                        lines=2
                    )
                    convert_btn = gr.Button("Convert to Phonemes")

                    phoneme_edit = gr.Textbox(
                        label="Phonemes (editable)",
                        placeholder="Phonemes will appear here. Edit them and generate.",
                        lines=3
                    )

                    phoneme_speed = gr.Slider(
                        minimum=0.5, maximum=2.0, value=1.0, step=0.1,
                        label="Speed"
                    )

                    generate_phoneme_btn = gr.Button("🎙️ Generate from Phonemes", variant="primary")

                with gr.Column():
                    phoneme_audio = gr.Audio(label="Generated Audio", interactive=False)
                    phoneme_waveform = gr.Image(label="Waveform", height=150)
                    phoneme_info = gr.Textbox(label="Info", interactive=False)

        # ====================================================================
        # Voice Preview Tab
        # ====================================================================
        with gr.Tab("🎧 Voice Preview"):
            gr.Markdown("Preview individual voices to help with your mix decisions.")

            preview_audio = gr.Audio(label="Preview", interactive=False)

            gr.Markdown("**Click a voice to preview:**")

            with gr.Row():
                for k, v in list(VOICES.items())[:5]:
                    btn = gr.Button(f"{v['name']}", size="sm")
                    btn.click(fn=lambda vk=k: preview_voice(vk), outputs=[preview_audio])

            with gr.Row():
                for k, v in list(VOICES.items())[5:10]:
                    btn = gr.Button(f"{v['name']}", size="sm")
                    btn.click(fn=lambda vk=k: preview_voice(vk), outputs=[preview_audio])

            with gr.Row():
                for k, v in list(VOICES.items())[10:]:
                    btn = gr.Button(f"{v['name']}", size="sm")
                    btn.click(fn=lambda vk=k: preview_voice(vk), outputs=[preview_audio])

        # ====================================================================
        # Batch Processing Tab
        # ====================================================================
        with gr.Tab("📦 Batch Mode"):
            gr.Markdown("Generate audio for multiple lines at once. Each line becomes a separate audio file.")

            batch_input = gr.Textbox(
                label="Texts (one per line)",
                placeholder="Line 1\nLine 2\nLine 3",
                lines=6
            )

            batch_speed = gr.Slider(
                minimum=0.5, maximum=2.0, value=1.0, step=0.1,
                label="Speed"
            )

            batch_btn = gr.Button("🎙️ Generate All", variant="primary")

            batch_output = gr.File(label="Generated Files", file_count="multiple")

            gr.Markdown("*Uses the voice mix and effects from the Generate tab*")

        # ====================================================================
        # History Tab
        # ====================================================================
        with gr.Tab("📜 History"):
            gr.Markdown("Replay recent generations.")

            history_dropdown = gr.Dropdown(
                choices=[],
                label="Select from history",
                interactive=True
            )
            refresh_history_btn = gr.Button("🔄 Refresh")

            history_audio = gr.Audio(label="Replay", interactive=False)
            history_phonemes = gr.Textbox(label="Phonemes", interactive=False)

            def refresh_history():
                choices = get_history_choices()
                return gr.update(choices=choices, value=choices[0] if choices else None)

            def play_history(selection):
                if not selection:
                    return None, ""
                choices = get_history_choices()
                try:
                    idx = choices.index(selection)
                    return replay_history(idx)
                except:
                    return None, ""

            refresh_history_btn.click(fn=refresh_history, outputs=[history_dropdown])
            history_dropdown.change(fn=play_history, inputs=[history_dropdown], outputs=[history_audio, history_phonemes])

        # ====================================================================
        # Presets Tab
        # ====================================================================
        with gr.Tab("💾 Presets"):
            gr.Markdown("Save and manage your custom voice blends.")

            with gr.Row():
                with gr.Column():
                    preset_name_input = gr.Textbox(label="Preset Name", placeholder="My Custom Voice")
                    save_preset_btn = gr.Button("💾 Save Current Mix as Preset", variant="primary")
                    save_status = gr.Textbox(label="Status", interactive=False)

                with gr.Column():
                    saved_presets_dropdown = gr.Dropdown(
                        choices=list(get_saved_presets().keys()),
                        label="Saved Presets"
                    )
                    delete_preset_btn = gr.Button("🗑️ Delete Selected", variant="stop")
                    refresh_saved_btn = gr.Button("🔄 Refresh List")

            gr.Markdown("### Current Mix Preview")
            mix_preview = gr.JSON(label="Voice Weights")

            def update_mix_preview(*slider_values):
                return get_voice_weights_from_sliders(*slider_values)

            def do_save_preset(name, *slider_values):
                weights = get_voice_weights_from_sliders(*slider_values)
                return save_preset(name, weights)

            def do_delete_preset(name):
                if name:
                    return delete_preset(name), gr.update(choices=list(get_saved_presets().keys()))
                return "Select a preset to delete", gr.update()

            def refresh_saved():
                return gr.update(choices=list(get_saved_presets().keys()))

        # ====================================================================
        # Settings Tab
        # ====================================================================
        with gr.Tab("⚙️ Settings"):
            gr.Markdown("### Device Settings")

            device_info = gr.Markdown(f"""
            **Current device:** {DEVICE}

            **Available:**
            - CPU: ✅
            - CUDA: {'✅' if CUDA_AVAILABLE else '❌'}
            - MPS (Apple Silicon): {'✅ Enabled' if MPS_AVAILABLE and MPS_ENABLED else ('⚠️ Available but not enabled' if MPS_AVAILABLE else '❌')}

            {'💡 **To enable MPS:** Restart with `PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python voice_mixer.py`' if MPS_AVAILABLE and not MPS_ENABLED else ''}
            """)

            gpu_toggle = gr.Checkbox(
                label="Use GPU",
                value=(DEVICE != 'cpu'),
                interactive=(CUDA_AVAILABLE or (MPS_AVAILABLE and MPS_ENABLED))
            )
            gpu_status = gr.Textbox(label="Status", interactive=False)

            gpu_toggle.change(fn=toggle_gpu, inputs=[gpu_toggle], outputs=[gpu_status])

    # ====================================================================
    # Event Handlers
    # ====================================================================

    # Collect all effect inputs
    effect_inputs = [reverb_slider, echo_slider, pitch_slider, warmth_slider, normalize_check]

    # Main generation
    generate_btn.click(
        fn=generate_audio,
        inputs=[text_input, speed_slider] + effect_inputs + sliders,
        outputs=[audio_output, info_output, phonemes_output, waveform_output]
    )

    # Streaming generation
    stream_btn.click(
        fn=generate_streaming,
        inputs=[text_input, speed_slider] + effect_inputs + sliders,
        outputs=[stream_output]
    )

    # Get phonemes only
    get_phonemes_btn.click(
        fn=get_phonemes,
        inputs=[text_input],
        outputs=[phonemes_output]
    )

    # Preset loading
    preset_dropdown.change(
        fn=load_preset,
        inputs=[preset_dropdown],
        outputs=sliders
    )

    # Refresh presets dropdown
    refresh_presets_btn.click(
        fn=lambda: gr.update(choices=get_all_presets()),
        outputs=[preset_dropdown]
    )

    # Reset sliders
    reset_btn.click(
        fn=lambda: [0] * len(VOICE_KEYS),
        outputs=sliders
    )

    # Phoneme editor
    convert_btn.click(
        fn=get_phonemes,
        inputs=[phoneme_text_input],
        outputs=[phoneme_edit]
    )

    generate_phoneme_btn.click(
        fn=generate_from_phonemes,
        inputs=[phoneme_edit, phoneme_speed] + effect_inputs + sliders,
        outputs=[phoneme_audio, phoneme_info, phoneme_waveform]
    )

    # Batch processing
    batch_btn.click(
        fn=batch_generate,
        inputs=[batch_input, batch_speed] + effect_inputs + sliders,
        outputs=[batch_output]
    )

    # Save preset
    save_preset_btn.click(
        fn=do_save_preset,
        inputs=[preset_name_input] + sliders,
        outputs=[save_status]
    )

    # Delete preset
    delete_preset_btn.click(
        fn=do_delete_preset,
        inputs=[saved_presets_dropdown],
        outputs=[save_status, saved_presets_dropdown]
    )

    # Refresh saved presets
    refresh_saved_btn.click(
        fn=refresh_saved,
        outputs=[saved_presets_dropdown]
    )

    # Update mix preview when sliders change
    for slider in sliders:
        slider.change(
            fn=update_mix_preview,
            inputs=sliders,
            outputs=[mix_preview]
        )

# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("🎛️  Kokoro Voice Mixer")
    print("=" * 50)
    print(f"Device: {DEVICE}")
    print(f"Presets directory: {PRESETS_DIR}")
    print("Starting server at http://localhost:7860")
    print("=" * 50 + "\n")

    app.launch(server_name="0.0.0.0", server_port=7860)
