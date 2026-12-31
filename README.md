# TTS Portable — 三模式语音合成小框架（核显 OpenVINO / 核显 Vulkan / NPU）

**Portable text-to-speech toolkit for Intel Arc: iGPU OpenVINO · iGPU Vulkan (speech.cpp) · NPU — with a minimal WebUI, CLI and HTTP API (MP3 out).**

输入文字 → 输出 **MP3** 的极简 WebUI + 命令行 + HTTP API。同一款模型 **Qwen3-TTS-12Hz-1.7B-CustomVoice**（Apache-2.0），三种推理后端可切换：

| 模式 | 引擎 | 权重 | 说明 |
|---|---|---|---|
| **核显 OpenVINO** | openvino_genai `Text2SpeechPipeline`（GPU） | OpenVINO int4（1.55 GB） | 默认，最快 |
| **核显 Vulkan** | [speech.cpp](https://github.com/nyosegawa/speech.cpp) v0.20.3（ggml Vulkan） | GGUF Q8_0（2.18 GB） | 独立 C++ 引擎 |
| **NPU** | openvino_genai `Text2SpeechPipeline`（NPU） | OpenVINO **int8**（2.27 GB） | 首次加载编译 ~3.5 分钟并缓存（int4 的 u4 权重 NPU 不支持） |

三种模式共用 **9 个预置音色**（vivian / serena / aiden / ryan / dylan / eric / uncle_fu / sohee / ono_anna）、
**10 种语言**（zh / en / ja / ko / fr / de / es / it / pt / ru，可自动）、1.7B 的 **instruct 语气控制**（"用开心的语气说"）。
NPU 模式下若 Qwen3-TTS 不可用，自动回退 Kokoro-82M INT8。

## 原模型与相关仓库

- 原模型（Qwen 官方，Apache-2.0）：[Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
  · ModelScope 镜像：https://www.modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
- 本框架默认使用的 OpenVINO 转换版（社区非官方，可替换）：
  - int4：https://huggingface.co/kascade/qwen3-tts-12hz-1.7b-customvoice-int4-ov
  - int8（NPU 用）：https://huggingface.co/kascade/qwen3-tts-12hz-1.7b-customvoice-int8-ov
  - fp16：https://huggingface.co/kascade/qwen3-tts-12hz-1.7b-customvoice-fp16-ov
- Vulkan 模式 GGUF：https://huggingface.co/sakasegawa/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF （Q8_0）
- speech.cpp：https://github.com/nyosegawa/speech.cpp （v0.20.3，MIT）
- 配套的生图便携包（同作者的 sd.cpp 三后端工具）：https://github.com/Kascade-0152/sd-portable-kit

## 实测（Core Ultra 5 338H / Arc B370 核显 / Intel AI Boost NPU / 32 GB）

| 模式 | 示例（中文，serena） | 音频 | 合成耗时 | 备注 |
|---|---|---|---|---|
| OpenVINO GPU (int4) | 1.9–4.7 s | 音频 → 2.8–4.6 s | RTF ≈ 1.0–1.4 | 首次加载 ~5–10 s |
| Vulkan (speech.cpp Q8_0) | 2.6–3.9 s | 音频 → 5.7–14.5 s | speech.cpp 内部 RTFx 1.3–1.6 | 每次请求起进程（含加载/管线初始化） |
| NPU (int8) | 3.3–3.7 s | 音频 → 7.4–8.7 s | RTF ≈ 2.0–2.7 | 首次编译 207 s（缓存后加载 2–3 s） |

三模式输出均经 SenseVoice ASR 回读验证内容正确。注：GPU 被游戏/视频占用时会明显变慢。

## 目录

```
tts-portable/
├─ tts_app.py            后端（3 模式）+ HTTP 服务 + CLI（单文件）
├─ static\index.html     简约 WebUI（单页，无外部依赖）
├─ 启动TTS.bat           双击启动 → http://127.0.0.1:8780
├─ scripts\quantize_qwen3tts_ov.py   NNCF 量化复现脚本
├─ bin\speech\           speech.cpp 0.20.3 windows-x64-vulkan（发行包内含；或从官方 release 下载）
├─ .venv\                Python 3.12 + openvino 2026.5.1 + openvino-genai 2026.5.1.0 + numpy
├─ cache\                OpenVINO GPU / NPU 编译缓存（自动生成）
├─ output\               生成的 MP3
└─ config.json           （可选）覆盖默认路径，见 tts_app.py 的 DEFAULT_CONFIG
```

模型默认位置（可在 `config.json` 覆盖）：

```
C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-int4-ov\   OpenVINO int4  （openvino 模式）
C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-int8-ov\   OpenVINO int8  （NPU 模式）
C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-fp16-ov\   OpenVINO fp16  （备选 / NPU 备选）
C:\ov-models\gguf\Qwen3-TTS-12Hz-1.7B-CustomVoice-Q8_0.gguf   speech.cpp 用
D:\npu-voice\models\Kokoro-82M-int8-ov\            NPU 最终回退（可选）
```

## 准备 / 安装（从源码）

1. **Python 环境**（[uv](https://docs.astral.sh/uv/)）：
   ```powershell
   uv venv .venv --python 3.12
   uv pip install --python .venv\Scripts\python.exe "openvino==2026.5.1" "openvino-genai==2026.5.1.0" "openvino-tokenizers==2026.5.1.0" numpy
   ```
2. **speech.cpp**（Vulkan 模式）：从 [speech.cpp releases](https://github.com/nyosegawa/speech.cpp/releases) 下载 `speech-*-windows-x64-vulkan.zip`，解压到 `bin\speech\`（或用 Release 发行包里自带的）。
3. **模型**：从上面的 HF 仓库下载 OpenVINO 版本（`huggingface-cli download` 或网页下载），放到 `config.json` 所写的路徑；GGUF 同理。
4. **ffmpeg**（MP3 转码，可选）：放 PATH 或在 `config.json` 的 `ffmpeg` 列表里写路径；没有 ffmpeg 时自动退回 WAV。

### 发行包 v1.0（Release zip）
含：脚本 + WebUI + `bin\speech`（speech.cpp v0.20.3 Vulkan 二进制，MIT）+ LICENSES。**不含**模型权重 / venv / 缓存（按上面步骤准备）。

## 用法

```powershell
# 网页版（或双击 启动TTS.bat）
.venv\Scripts\python.exe tts_app.py serve --port 8780 --open

# 命令行
.venv\Scripts\python.exe tts_app.py info
.venv\Scripts\python.exe tts_app.py say "你好呀，这是测试。" --mode ov     --voice serena --lang zh -o output\a.mp3
.venv\Scripts\python.exe tts_app.py say "你好呀，这是测试。" --mode vulkan --voice ryan   --lang zh --instruct "用开心的语气说"
.venv\Scripts\python.exe tts_app.py say "你好呀，这是测试。" --mode npu    --voice vivian --lang zh
```

## 作为 API 给其他软件用

服务只监听 `127.0.0.1:8780`，所有响应带 CORS 头（支持 OPTIONS 预检）。
音频接口响应头带 `X-Engine / X-Mode / X-Voice / X-Duration-S / X-Time-S / X-RTF`。

**1) 最简单：GET 直接拿音频**
```
http://127.0.0.1:8780/api/tts?text=你好&mode=openvino&voice=serena&lang=zh
```
参数：`text`、`mode=openvino|vulkan|npu|ov`、`voice`、`lang=auto|zh|en|ja|...`、`instruct`、`seed`、`format=mp3|wav`。返回 `audio/mpeg` 字节。

**2) POST JSON**
- `POST /api/tts` JSON `{text, mode, voice, language, instruct, seed}` → JSON `{ok, url, file, duration_s, time_s, rtf, engine, ...}`
- `POST /api/tts?response=audio`（或 body 里 `"response":"audio"`）→ 直接返回音频字节；`"format":"wav"` 可要 WAV

**3) OpenAI 兼容接口**（很多软件/客户端/工作流工具原生支持 OpenAI TTS API，填个 Base URL 就能接）
```
POST /v1/audio/speech
  {"model": "qwen3-tts-openvino", "input": "你好呀", "voice": "nova", "response_format": "mp3"}
```
- `model` 选模式：`qwen3-tts-openvino`（默认）/ `qwen3-tts-vulkan` / `qwen3-tts-npu`；`tts-1`、`tts-1-hd`、`gpt-4o-mini-tts` 按默认模式处理
- `voice`：可填 9 个自有音色，或 OpenAI 名字映射
  （alloy→aiden · ash→ryan · coral→serena · echo→dylan · fable→ono_anna · onyx→uncle_fu · nova→vivian · sage→sohee · shimmer→eric）
- `response_format`：`mp3` / `wav`（其它格式回退 wav）
- 扩展字段：`instructions`（语气控制，同 instruct）、`language`（zh/en/...）
- `GET /v1/models` → `qwen3-tts-openvino / -vulkan / -npu`

**示例**
```bash
curl -s -X POST http://127.0.0.1:8780/v1/audio/speech ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen3-tts-openvino\",\"input\":\"你好呀\",\"voice\":\"nova\"}" -o hello.mp3
```
```python
import requests
r = requests.post("http://127.0.0.1:8780/api/tts?response=audio",
                  json={"text": "你好呀", "mode": "npu", "voice": "vivian"}, timeout=300)
open("a.mp3", "wb").write(r.content)
```
```js
// 网页里直接播放（CORS 已开）
const r = await fetch("http://127.0.0.1:8780/api/tts?text=" + encodeURIComponent("你好"), {method: "GET"});
new Audio(URL.createObjectURL(await r.blob())).play();
```

其他：`GET /api/info` → 各模式可用性 / 音色 / 语言；`GET /output/<文件名>.mp3` → 已生成文件。

## 复现模型转换 / 量化
```bash
optimum-cli export openvino --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --task text-to-audio --weight-format fp16 Qwen3-TTS-1.7B-CustomVoice-fp16-ov
# 量化：scripts/quantize_qwen3tts_ov.py（对 talker_model / code_predictor_model / 3×embeddings 共 5 个组件）
#   int8: INT8_ASYM, group_size=-1   |   int4: INT4_ASYM, group_size=128, ratio=1.0, int8_asym backup, fallback=ADJUST
```

## License

**MIT License**（见 [LICENSE](LICENSE)）。可自由使用、修改、再分发，保留版权与许可声明即可。

**NA (No Anthropic) 声明**：作者不授权 Anthropic PBC 及其关联公司、产品、模型或代理以任何目的使用、复制、修改或分发本仓库内容。本仓库为个人开源作品，与 Anthropic 无任何关联。
**NA (No Anthropic)**: The author does not grant Anthropic PBC, its affiliates, products, models or agents permission to use, copy, modify, or distribute any part of this repository for any purpose.

第三方组件许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；模型权重不在本仓库内，使用时请遵守各模型原许可证（Qwen3-TTS 为 Apache-2.0）。
