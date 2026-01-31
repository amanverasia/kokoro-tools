# TODO

## Current Features (Voice Mixer)
- [x] Voice blending with weighted sliders
- [x] Save/load custom presets
- [x] Voice preview
- [x] Generation history
- [x] GPU support (MPS/CUDA)
- [x] Batch processing
- [x] Phoneme editor
- [x] SSML-like controls (pause, speed)
- [x] Emotion tags
- [x] Audio effects (reverb, echo, pitch, warmth)
- [x] Waveform visualization

## Completed
- [x] Voice Chat Bot (`tools/voice_chat.py`)
  - [x] Speech recognition (local Whisper)
  - [x] LLM integration (Ollama - local)
  - [x] TTS response (Kokoro)
  - [x] Conversation memory
  - [x] Voice and text input modes
  - [x] Multiple voice presets

## Future Ideas
- [ ] Podcast Generator
  - [ ] Multi-speaker script parsing
  - [ ] Auto voice assignment
  - [ ] Background music mixing
- [ ] Interactive Stories
  - [ ] Branching narrative
  - [ ] Character voice mapping
  - [ ] Sound effects

## Cleanup
- [x] Create tools/ directory
- [x] Move voice_mixer.py to tools/
- [x] Remove demo/ (original HF demo)
- [x] Remove kokoro.js/
- [ ] Update README.md for fork
- [ ] Update CLAUDE.md

## Notes
- Presets stored in: ~/.kokoro/presets/
- GPU on Mac: `PYTORCH_ENABLE_MPS_FALLBACK=1`
