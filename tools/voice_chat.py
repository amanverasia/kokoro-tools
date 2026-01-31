"""
Kokoro Voice Chat Bot - Talk to an AI that speaks back

Architecture:
1. Record your voice (Gradio mic input)
2. Transcribe with Whisper (local)
3. Send to Ollama LLM (local)
4. Speak response with Kokoro TTS

Requirements:
- pip install openai-whisper
- Ollama installed and running (https://ollama.ai)
- A model pulled: ollama pull llama3.2

Run with: uv run python tools/voice_chat.py
"""

import gradio as gr
import torch
import numpy as np
import os
import json
import tempfile
import wave
from pathlib import Path
from datetime import datetime
from typing import Optional, Generator
import sys
import requests

# Add parent directory for kokoro imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from kokoro import KPipeline, KModel

# ============================================================================
# Configuration
# ============================================================================

SAMPLE_RATE = 24000
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "gemma3:4b-cloud"

# System prompt for the assistant
SYSTEM_PROMPT = """You are a friendly, conversational AI assistant with a warm personality.
Keep your responses concise and natural - aim for 1-3 sentences unless the user asks for more detail.
You're having a voice conversation, so be casual and engaging.
Don't use markdown, bullet points, or formatting - just natural speech."""

# ============================================================================
# Device Setup
# ============================================================================

MPS_AVAILABLE = torch.backends.mps.is_available()
CUDA_AVAILABLE = torch.cuda.is_available()
MPS_ENABLED = os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1'

if CUDA_AVAILABLE:
    DEVICE = 'cuda'
elif MPS_AVAILABLE and MPS_ENABLED:
    DEVICE = 'mps'
else:
    DEVICE = 'cpu'

print(f"🖥️  Device: {DEVICE}")

# ============================================================================
# Whisper STT
# ============================================================================

whisper_models = {}  # Cache for different model sizes
current_whisper_model = None
current_whisper_size = None

WHISPER_MODELS = {
    'tiny': 'Tiny (fastest, least accurate)',
    'base': 'Base (fast, good accuracy)',
    'small': 'Small (balanced)',
    'medium': 'Medium (slower, better accuracy)',
    'large': 'Large (slowest, best accuracy)',
}

def load_whisper(model_size: str = "base"):
    """Load Whisper model for speech recognition."""
    global whisper_models, current_whisper_model, current_whisper_size

    if model_size in whisper_models:
        current_whisper_model = whisper_models[model_size]
        current_whisper_size = model_size
        return current_whisper_model

    print(f"🔄 Loading Whisper {model_size} model...")
    try:
        import whisper
        whisper_models[model_size] = whisper.load_model(model_size)
        current_whisper_model = whisper_models[model_size]
        current_whisper_size = model_size
        print(f"✅ Whisper {model_size} loaded")
    except ImportError:
        print("❌ Whisper not installed. Run: pip install openai-whisper")
        raise
    return current_whisper_model

def transcribe_audio(audio_path: str, model_size: str = "base") -> str:
    """Transcribe audio file to text using Whisper."""
    model = load_whisper(model_size)
    result = model.transcribe(audio_path)
    return result["text"].strip()

# ============================================================================
# Kokoro TTS
# ============================================================================

print("🔄 Loading Kokoro TTS...")
tts_model = KModel(repo_id='hexgrad/Kokoro-82M').to(DEVICE).eval()
tts_pipeline = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M', model=tts_model)
print("✅ Kokoro TTS loaded")

# Voice cache
voice_cache = {}

def load_voice(voice_name: str) -> torch.Tensor:
    if voice_name not in voice_cache:
        voice_cache[voice_name] = tts_pipeline.load_single_voice(voice_name)
    return voice_cache[voice_name]

def blend_voices(weights: dict) -> torch.Tensor:
    total = sum(weights.values())
    if total == 0:
        return load_voice('af_heart').to(DEVICE)

    normalized = {k: v/total for k, v in weights.items() if v > 0}
    blended = None

    for voice, weight in normalized.items():
        tensor = load_voice(voice).to(DEVICE)
        if blended is None:
            blended = tensor * weight
        else:
            blended = blended + tensor * weight

    return blended

def speak(text: str, voice_choice: str, speed: float = 1.0) -> tuple:
    """Generate speech from text."""
    if not text.strip():
        return None

    # Check if it's a single voice or a preset
    if voice_choice in KOKORO_VOICES:
        # Single voice
        voice = load_voice(voice_choice).to(DEVICE)
    elif voice_choice in VOICE_PRESETS:
        # Preset (blend)
        voice = blend_voices(VOICE_PRESETS[voice_choice]['weights'])
    else:
        # Default
        voice = load_voice('af_heart').to(DEVICE)

    audio_chunks = []

    for result in tts_pipeline(text, voice=voice, speed=speed):
        if result.audio is not None:
            audio_chunks.append(result.audio.cpu().numpy())

    if not audio_chunks:
        return None

    full_audio = np.concatenate(audio_chunks)
    return (SAMPLE_RATE, full_audio)

# ============================================================================
# Ollama LLM
# ============================================================================

def check_ollama() -> tuple[bool, str]:
    """Check if Ollama is running and list available models."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = [m["name"] for m in response.json().get("models", [])]
            return True, models
        return False, []
    except:
        return False, []

def chat_with_ollama(message: str, history: list, model: str = DEFAULT_MODEL) -> str:
    """Send message to Ollama and get response."""

    # Build messages array
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add history
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})

    # Add current message
    messages.append({"role": "user", "content": message})

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False
            },
            timeout=60
        )

        if response.status_code == 200:
            return response.json()["message"]["content"]
        else:
            return f"Error: {response.status_code}"
    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Make sure it's running (ollama serve)"
    except Exception as e:
        return f"Error: {str(e)}"

# ============================================================================
# Voice Chat Logic
# ============================================================================

def process_voice_input(audio, history, model, voice_choice, speed, whisper_model_size):
    """Process voice input: transcribe -> LLM -> TTS."""

    if audio is None:
        return history, None, "No audio recorded"

    # Save audio to temp file for Whisper
    sr, audio_data = audio

    # Convert to mono if stereo
    if len(audio_data.shape) > 1:
        audio_data = audio_data.mean(axis=1)

    # Normalize
    audio_data = audio_data.astype(np.float32)
    if audio_data.max() > 1.0:
        audio_data = audio_data / 32768.0

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_path = f.name
        # Write as 16-bit PCM
        audio_int16 = (audio_data * 32767).astype(np.int16)
        with wave.open(temp_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(audio_int16.tobytes())

    try:
        # 1. Transcribe with selected Whisper model
        user_text = transcribe_audio(temp_path, whisper_model_size)
        if not user_text:
            return history, None, "Couldn't understand audio"

        # Convert history from message format to tuples for ollama
        history_tuples = []
        i = 0
        while i < len(history):
            if i + 1 < len(history):
                user_msg = history[i].get('content', '') if isinstance(history[i], dict) else str(history[i])
                asst_msg = history[i+1].get('content', '') if isinstance(history[i+1], dict) else str(history[i+1])
                history_tuples.append((user_msg, asst_msg))
                i += 2
            else:
                i += 1

        # 2. Get LLM response
        assistant_text = chat_with_ollama(user_text, history_tuples, model)

        # 3. Update history in new message format
        new_history = list(history) + [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text}
        ]

        # 4. Generate speech
        audio_response = speak(assistant_text, voice_choice, speed)

        status = f"You: {user_text}"

        return new_history, audio_response, status

    finally:
        # Cleanup temp file
        os.unlink(temp_path)

def process_text_input(text, history, model, voice_choice, speed):
    """Process text input (for testing without mic)."""

    if not text.strip():
        return history, None, "", "No text entered"

    # Convert history from message format to tuples for ollama
    history_tuples = []
    i = 0
    while i < len(history):
        if i + 1 < len(history):
            user_msg = history[i].get('content', '') if isinstance(history[i], dict) else history[i][0]
            asst_msg = history[i+1].get('content', '') if isinstance(history[i+1], dict) else history[i][1]
            history_tuples.append((user_msg, asst_msg))
            i += 2
        else:
            i += 1

    # Get LLM response
    assistant_text = chat_with_ollama(text, history_tuples, model)

    # Update history in new message format
    new_history = list(history) + [
        {"role": "user", "content": text},
        {"role": "assistant", "content": assistant_text}
    ]

    # Generate speech
    audio_response = speak(assistant_text, voice_choice, speed)

    status = f"You: {text}"

    return new_history, audio_response, "", status

def clear_history():
    """Clear conversation history."""
    return [], None, "Conversation cleared"

# ============================================================================
# Kokoro Voices
# ============================================================================

KOKORO_VOICES = {
    # Female American
    'af_bella': '🔥 Bella (warm, sultry)',
    'af_nicole': '🎧 Nicole (soft, whisper)',
    'af_heart': '❤️ Heart (clear, expressive)',
    'af_aoede': '🎵 Aoede (melodic)',
    'af_kore': '🌙 Kore (gentle)',
    'af_sarah': '💼 Sarah (professional)',
    'af_nova': '✨ Nova (bright)',
    'af_sky': '☁️ Sky (airy)',
    'af_jessica': '🎭 Jessica (dramatic)',
    'af_river': '🌊 River (flowing)',
    # Male American
    'am_michael': '🎤 Michael (deep)',
    'am_fenrir': '🐺 Fenrir (powerful)',
    'am_adam': '👔 Adam (neutral)',
}

# Voice presets (blends)
VOICE_PRESETS = {
    'friendly': {
        'name': '😊 Friendly (blend)',
        'weights': {'af_heart': 0.5, 'af_bella': 0.3, 'af_nova': 0.2}
    },
    'calm': {
        'name': '🧘 Calm (blend)',
        'weights': {'af_kore': 0.5, 'af_river': 0.3, 'af_nicole': 0.2}
    },
    'energetic': {
        'name': '⚡ Energetic (blend)',
        'weights': {'af_nova': 0.5, 'af_heart': 0.3, 'af_bella': 0.2}
    },
    'professional': {
        'name': '💼 Professional (blend)',
        'weights': {'af_sarah': 0.6, 'af_heart': 0.4}
    },
    'warm': {
        'name': '🔥 Warm (blend)',
        'weights': {'af_bella': 0.6, 'af_heart': 0.4}
    },
}

# ============================================================================
# UI
# ============================================================================

# Check Ollama on startup
ollama_ok, available_models = check_ollama()
if ollama_ok:
    print(f"✅ Ollama connected. Models: {', '.join(available_models[:5])}")
else:
    print("⚠️  Ollama not running. Start it with: ollama serve")
    available_models = [DEFAULT_MODEL]

with gr.Blocks(title="Kokoro Voice Chat") as app:
    gr.Markdown("# 🎙️ Kokoro Voice Chat")
    gr.Markdown("*Talk to an AI that speaks back - fully local with Ollama + Whisper + Kokoro*")

    if not ollama_ok:
        gr.Markdown("⚠️ **Ollama not detected.** Start it with `ollama serve` and pull a model: `ollama pull llama3.2`")

    # State
    chat_history = gr.State([])

    with gr.Row():
        with gr.Column(scale=1):
            # Input methods
            with gr.Tab("🎤 Voice"):
                audio_input = gr.Audio(
                    sources=["microphone"],
                    type="numpy",
                    label="Record your message"
                )
                voice_submit_btn = gr.Button("🎤 Send Voice", variant="primary")

            with gr.Tab("⌨️ Text"):
                text_input = gr.Textbox(
                    label="Type your message",
                    placeholder="Type here if you prefer not to use voice...",
                    lines=2
                )
                text_submit_btn = gr.Button("📝 Send Text", variant="primary")

            # Settings
            with gr.Accordion("⚙️ Settings", open=True):
                gr.Markdown("**LLM**")
                model_dropdown = gr.Dropdown(
                    choices=available_models if available_models else [DEFAULT_MODEL],
                    value=available_models[0] if available_models else DEFAULT_MODEL,
                    label="Ollama Model"
                )

                gr.Markdown("**Speech Recognition (Whisper)**")
                whisper_dropdown = gr.Dropdown(
                    choices=[(v, k) for k, v in WHISPER_MODELS.items()],
                    value='base',
                    label="Whisper Model"
                )

                gr.Markdown("**Text-to-Speech (Kokoro)**")
                voice_dropdown = gr.Dropdown(
                    choices=[("── Single Voices ──", None)] +
                            [(name, key) for key, name in KOKORO_VOICES.items()] +
                            [("── Blended Presets ──", None)] +
                            [(v['name'], k) for k, v in VOICE_PRESETS.items()],
                    value='af_heart',
                    label="Voice"
                )
                speed_slider = gr.Slider(0.7, 1.5, 1.0, step=0.1, label="Speech Speed")

            clear_btn = gr.Button("🗑️ Clear Conversation")
            status_output = gr.Textbox(label="Status", interactive=False)

        with gr.Column(scale=1):
            # Chat display
            chatbot = gr.Chatbot(
                label="Conversation",
                height=400
            )

            # Audio response
            audio_output = gr.Audio(
                label="Assistant Response",
                autoplay=True,
                interactive=False
            )

    # Event handlers
    voice_submit_btn.click(
        fn=process_voice_input,
        inputs=[audio_input, chat_history, model_dropdown, voice_dropdown, speed_slider, whisper_dropdown],
        outputs=[chat_history, audio_output, status_output]
    ).then(
        fn=lambda h: h,
        inputs=[chat_history],
        outputs=[chatbot]
    )

    text_submit_btn.click(
        fn=process_text_input,
        inputs=[text_input, chat_history, model_dropdown, voice_dropdown, speed_slider],
        outputs=[chat_history, audio_output, text_input, status_output]
    ).then(
        fn=lambda h: h,
        inputs=[chat_history],
        outputs=[chatbot]
    )

    # Also submit on Enter key for text
    text_input.submit(
        fn=process_text_input,
        inputs=[text_input, chat_history, model_dropdown, voice_dropdown, speed_slider],
        outputs=[chat_history, audio_output, text_input, status_output]
    ).then(
        fn=lambda h: h,
        inputs=[chat_history],
        outputs=[chatbot]
    )

    clear_btn.click(
        fn=lambda: ([], None, "Conversation cleared"),
        outputs=[chat_history, audio_output, status_output]
    ).then(
        fn=lambda: [],
        outputs=[chatbot]
    )

# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("🎙️ Kokoro Voice Chat")
    print("=" * 50)
    print(f"Device: {DEVICE}")
    print(f"Ollama: {'Connected' if ollama_ok else 'Not running'}")
    print("Starting server at http://localhost:7862")
    print("=" * 50)
    print("\nTip: Make sure Ollama is running (ollama serve)")
    print("     and you have a model (ollama pull llama3.2)\n")

    app.launch(server_name="0.0.0.0", server_port=7862)
