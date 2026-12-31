@echo off
rem TTS Portable - three-mode text-to-speech WebUI
rem   [1] iGPU OpenVINO (Qwen3-TTS-1.7B)   [2] iGPU Vulkan (speech.cpp)   [3] NPU
cd /d "%~dp0"
".venv\Scripts\python.exe" tts_app.py serve --port 8780 --open %*
if errorlevel 1 pause
