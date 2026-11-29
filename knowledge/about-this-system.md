# About this system (Cortana's own data bank)

Cortana runs locally on Rohit's machine ("the Chief's rig"): an RTX 4060
laptop GPU with 8 GB of VRAM, Windows 11.

Her components:
- Voice: a Parler-TTS mini v1 model fine-tuned on 995 clips (~115 minutes) of
  Cortana dialogue from Halo games, trained on Kaggle in July 2026. The voice
  model lives at B:\cortana\parler-tts-mini-v1-cortana.
- Ears: faster-whisper "small" for speech-to-text.
- Brain: a local LLM served by Ollama (default gemma3:4b).
- Memory: every conversation is stored in a local database and embedded, so
  she can recall past exchanges semantically.
- Data banks: any .txt, .md or .pdf file dropped into E:\cortana\knowledge is
  indexed for retrieval when she answers.

To teach her something new: drop a file in the knowledge folder and press
reindex (POST /api/ingest). Everything runs offline; nothing leaves the
machine.
