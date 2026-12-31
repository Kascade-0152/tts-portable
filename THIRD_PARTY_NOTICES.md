# Third-party notices

本仓库脚本通过命令行调用 / 导入以下第三方软件。仓库与发行包**不包含**模型权重；发行包含
speech.cpp 官方二进制（MIT）。其余组件仅依赖用户自行安装（pip / PATH）。

| 组件 | 用途 | 许可 | 来源 |
|---|---|---|---|
| Qwen3-TTS-12Hz-1.7B-CustomVoice | 语音合成模型（OpenVINO 转换版 / GGUF 另见各仓库） | Apache-2.0（© Qwen Team, Alibaba） | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice |
| speech.cpp（nyosegawa） | Vulkan/CPU TTS 引擎（`bin\speech\`，v0.20.3 windows-x64-vulkan） | MIT | https://github.com/nyosegawa/speech.cpp |
| ggml | speech.cpp 的计算后端（随其发布为 `ggml*.dll`） | MIT | https://github.com/ggml-org/ggml |
| OpenVINO / OpenVINO GenAI / openvino-tokenizers（Intel） | OpenVINO GPU/NPU 推理 | Apache-2.0 | https://github.com/openvinotoolkit/openvino , https://github.com/openvinotoolkit/openvino.genai |
| optimum-intel（Hugging Face × Intel）、NNCF | 模型导出 / 量化（仅用于制作转换版，运行时不依赖） | Apache-2.0 | https://github.com/huggingface/optimum-intel , https://github.com/openvinotoolkit/nncf |
| NumPy | 数组处理 | BSD-3-Clause | https://numpy.org |
| ffmpeg（可选，用户自备） | WAV → MP3 转码（libmp3lame） | LGPL/GPL（本仓库不打包） | https://ffmpeg.org |
| uv（Astral） | 创建 Python 虚拟环境 | Apache-2.0 / MIT | https://github.com/astral-sh/uv |

## 模型权重

- 本仓库/发行包**不包含**模型权重。用户自行下载的 Qwen3-TTS 转换版与 GGUF 受各自仓库许可证约束（Apache-2.0）。
- 社区 OpenVINO 转换版（`kascade/qwen3-tts-12hz-1.7b-customvoice-*-ov`）为**非官方**格式转换，与原模型作者无关。
- `tts_app.py` 仅在本机 `127.0.0.1` 提供服务，请勿暴露公网。
