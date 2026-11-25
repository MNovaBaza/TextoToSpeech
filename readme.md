# Local Chinese Text-to-Speech (Qwen3-TTS)

A lightweight, local web interface for Mandarin Chinese text-to-speech powered by **Qwen3-TTS (1.7B)** and **FastAPI**.

## Prerequisites
* **OS:** Windows 11 (or Linux)
* **GPU:** NVIDIA GPU with 6 GB+ VRAM and CUDA 12.8+ drivers
* **Python:** Python 3.12 (64-bit)
* **FFmpeg:** Required for `.mp3` export (`winget install Gyan.FFmpeg` on Windows)

## Setup & Installation

1. **Create and activate a Python 3.12 virtual environment:**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1