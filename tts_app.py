"""TTS Portable — 三模式语音合成小框架

  核显 OpenVINO : openvino_genai Text2SpeechPipeline (Qwen3-TTS-1.7B, GPU)
  核显 Vulkan   : speech.cpp (ggml, Vulkan GPU) + Qwen3-TTS-1.7B CustomVoice GGUF
  NPU           : OpenVINO NPU (优先 Qwen3-TTS；不可用时自动回退 Kokoro-82M INT8)

用法:
  python tts_app.py serve [--port 8780] [--open]    # 启动简约 WebUI（输入文字 → MP3）
  python tts_app.py info                            # 查看三种模式可用性
  python tts_app.py say "你好呀" [--mode ov|vulkan|npu] [--voice serena] [--lang zh]
                                  [--instruct "用开心的语气说"] [--seed 42] [-o out.mp3]
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output"
CACHE_DIR = ROOT / "cache"
SPEECH_DIR = ROOT / "bin" / "speech"
SPEECH_EXE = SPEECH_DIR / "speech.exe"
STATIC_DIR = ROOT / "static"
CONFIG_FILE = ROOT / "config.json"

DEFAULT_CONFIG = {
    # OpenVINO 模型目录（按顺序取第一个存在的；int4 优先）
    "ov_models": [
        r"C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-int4-ov",
        r"C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-int8-ov",
        r"C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-fp16-ov",
    ],
    # speech.cpp 用的 GGUF
    "gguf_models": [r"C:\ov-models\gguf\Qwen3-TTS-12Hz-1.7B-CustomVoice-Q8_0.gguf"],
    # NPU 模式尝试的 OpenVINO 模型顺序
    # （int4 的 u4 权重 NPU 编译器不支持 DynamicDequantizeOp；int8 已验证可跑，首次编译约 3-4 分钟并缓存）
    "npu_ov_models": [
        r"C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-int8-ov",
        r"C:\ov-models\Qwen3-TTS-1.7B-CustomVoice-fp16-ov",
    ],
    # NPU 最终回退引擎（Qwen3-TTS 都不可用时）
    "kokoro_model": r"D:\npu-voice\models\Kokoro-82M-int8-ov",
    "ffmpeg": [r"D:\音乐生成\ffmpeg\bin\ffmpeg.exe", "ffmpeg"],
    "ov_device": "GPU",
    "mp3_bitrate": "96k",
}

QWEN_VOICES = [
    ("vivian", "女 · 中文 明亮年轻"),
    ("serena", "女 · 中文 温柔"),
    ("aiden", "男 · 英文 阳光"),
    ("ryan", "男 · 英文 有力节奏"),
    ("dylan", "男 · 中文 北京青年"),
    ("eric", "男 · 中文 成都活泼"),
    ("uncle_fu", "男 · 中文 低沉醇厚"),
    ("sohee", "女 · 韩语 温暖"),
    ("ono_anna", "女 · 日语 轻快"),
]
QWEN_LANGS = [
    ("auto", "自动"), ("zh", "中文"), ("en", "English"), ("ja", "日本語"), ("ko", "한국어"),
    ("fr", "Français"), ("de", "Deutsch"), ("es", "Español"), ("it", "Italiano"),
    ("pt", "Português"), ("ru", "Русский"),
]
OV_LANG_FULL = {"zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean", "fr": "french",
                "de": "german", "es": "spanish", "it": "italian", "pt": "portuguese", "ru": "russian"}
SC_LANG = {"zh": "zh", "en": "en", "ja": "ja", "ko": "ko", "fr": "fr", "de": "de",
           "es": "es", "it": "it", "pt": "pt", "ru": "ru", "auto": "auto"}
KOKORO_LANGUAGES = ["en-us", "en-gb", "es", "fr-fr", "hi", "it", "pt-br"]
KOKORO_LANG_ALIASES = {
    "": "en-us", "en": "en-us", "en-us": "en-us", "en-gb": "en-gb", "es": "es", "es-es": "es",
    "fr": "fr-fr", "fr-fr": "fr-fr", "hi": "hi", "it": "it", "pt": "pt-br", "pt-br": "pt-br",
}
# OpenAI TTS 风格音色名 → Qwen3-TTS 音色（也接受直接填 9 个自有音色名）
OPENAI_VOICES = {"alloy": "aiden", "ash": "ryan", "coral": "serena", "echo": "dylan", "fable": "ono_anna",
                 "onyx": "uncle_fu", "nova": "vivian", "sage": "sohee", "shimmer": "eric"}
# OpenAI 兼容接口的 model 名 → 模式
MODEL_TO_MODE = {"qwen3-tts": "openvino", "qwen3-tts-openvino": "openvino", "qwen3-tts-vulkan": "vulkan",
                 "qwen3-tts-npu": "npu", "tts-1": "openvino", "tts-1-hd": "openvino", "gpt-4o-mini-tts": "openvino"}
MODEL_IDS = ["qwen3-tts-openvino", "qwen3-tts-vulkan", "qwen3-tts-npu"]


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        try:
            cfg.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    return cfg


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]", text or ""))


def find_ffmpeg(cfg) -> str | None:
    for cand in cfg.get("ffmpeg", []):
        if not cand:
            continue
        p = Path(cand)
        if p.exists():
            return str(p)
        w = shutil.which(cand)
        if w:
            return w
    return None


def write_wav(path: Path, audio: np.ndarray, sr: int):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def wav_to_mp3(wav_path: Path, mp3_path: Path, ffmpeg: str, bitrate="96k") -> bool:
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path),
           "-codec:a", "libmp3lame", "-b:a", str(bitrate), "-ac", "1", str(mp3_path)]
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0 and mp3_path.exists() and mp3_path.stat().st_size > 0


# ============================================================================
# Backends
# ============================================================================

class OpenVINOBackend:
    id = "openvino"
    label = "核显 OpenVINO"
    subtitle = "OpenVINO GenAI · Qwen3-TTS-1.7B"

    def __init__(self, cfg):
        self.cfg = cfg
        self.model_dir = next((c for c in cfg["ov_models"] if Path(c).is_dir()), None)
        self.pipe = None
        self.lock = threading.Lock()
        self.engine = None
        self.load_s = None

    def available(self):
        try:
            import openvino_genai  # noqa: F401
        except Exception:
            return False
        return self.model_dir is not None

    def _ensure(self):
        if self.pipe is None:
            import openvino_genai as og
            t0 = time.time()
            CACHE_DIR.mkdir(exist_ok=True)
            self.pipe = og.Text2SpeechPipeline(str(self.model_dir), self.cfg["ov_device"],
                                               CACHE_DIR=str(CACHE_DIR / "ov"))
            self.load_s = time.time() - t0

    def describe(self):
        name = Path(self.model_dir).name if self.model_dir else "模型缺失"
        return f"Qwen3-TTS-1.7B CustomVoice · OpenVINO {self.cfg['ov_device']} · {name}"

    def voices(self):
        return QWEN_VOICES

    def languages(self):
        return QWEN_LANGS

    def synth(self, text, voice="serena", language="auto", instruct="", seed=None):
        import openvino_genai  # noqa: F401
        with self.lock:
            self._ensure()
            lang = OV_LANG_FULL.get(language) or ("chinese" if has_cjk(text) else "english")
            kwargs = {"speaker": voice, "language": lang}
            if instruct:
                kwargs["instruct"] = instruct
            t0 = time.time()
            res = self.pipe.generate(text, **kwargs)
            dt = time.time() - t0
        sr = int(getattr(res, "output_sample_rate", 24000) or 24000)
        chunks = [np.asarray(s.data, dtype=np.float32).reshape(-1) for s in res.speeches]
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return {"audio": audio, "sr": sr, "time_s": round(dt, 2), "engine": self.describe(), "voice": voice}


class VulkanBackend:
    id = "vulkan"
    label = "核显 Vulkan"
    subtitle = "speech.cpp (ggml Vulkan) · Qwen3-TTS-1.7B GGUF"
    timeout_s = 600

    def __init__(self, cfg):
        self.cfg = cfg
        self.gguf = next((c for c in cfg["gguf_models"] if Path(c).is_file()), None)
        self.lock = threading.Lock()
        self.engine = None
        self.device = "gpu"

    def available(self):
        return SPEECH_EXE.is_file() and self.gguf is not None

    def describe(self):
        if not self.available():
            return "speech.cpp / GGUF 缺失"
        return f"speech.cpp Vulkan · Qwen3-TTS-1.7B CustomVoice Q8_0"

    def voices(self):
        return QWEN_VOICES

    def languages(self):
        return QWEN_LANGS

    def synth(self, text, voice="serena", language="auto", instruct="", seed=None):
        if not self.available():
            raise RuntimeError("Vulkan 模式不可用：缺少 speech.exe 或 GGUF 模型")
        OUT_DIR.mkdir(exist_ok=True)
        wav_path = OUT_DIR / f"tmp_{os.getpid()}_{int(time.time() * 1000)}.wav"
        cmd = [str(SPEECH_EXE), "tts", str(self.gguf),
               "--voice", voice, "--language", SC_LANG.get(language, "auto"),
               "--device", self.device, "-o", str(wav_path)]
        if instruct:
            cmd += ["--instructions", instruct]
        if seed is not None and int(seed) >= 0:
            cmd += ["--seed", str(int(seed))]
        send_text = str(text)
        if send_text.startswith("-"):
            send_text = " " + send_text
        cmd.append(send_text)
        with self.lock:
            t0 = time.time()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore",
                                   timeout=self.timeout_s, cwd=str(SPEECH_DIR))
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"Vulkan 合成超时（>{self.timeout_s}s）")
            dt = time.time() - t0
        err = (r.stderr or "") + (r.stdout or "")
        if r.returncode != 0 or not wav_path.exists():
            tail = "\n".join(err.strip().splitlines()[-4:])
            raise RuntimeError(f"speech.cpp 失败 (exit {r.returncode}): {tail}")
        audio, sr = read_wav(wav_path)
        try:
            wav_path.unlink()
        except OSError:
            pass
        m = re.search(r"([\d.]+) s of audio in ([\d.]+) s,\s*RTFx\s*([\d.]+)", err)
        note = f"RTFx {m.group(3)}" if m else ""
        return {"audio": audio, "sr": sr, "time_s": round(dt, 2),
                "engine": self.describe() + (f" ({note})" if note else ""), "voice": voice}


class NPUBackend:
    """NPU 模式：优先 Qwen3-TTS on NPU；不支持时回退 Kokoro-82M INT8 on NPU。"""
    id = "npu"
    label = "NPU"
    subtitle = "OpenVINO NPU · Qwen3-TTS / Kokoro"

    def __init__(self, cfg):
        self.cfg = cfg
        self.candidates = [c for c in cfg.get("npu_ov_models", cfg.get("ov_models", [])) if Path(c).is_dir()]
        self.model_dir = None
        self.kokoro_dir = Path(cfg.get("kokoro_model", "")) if cfg.get("kokoro_model") else None
        self.pipe = None
        self.kind = None          # "qwen" | "kokoro"
        self.lock = threading.Lock()
        self.load_s = None
        self.load_err = ""

    def available(self):
        try:
            import openvino_genai  # noqa: F401
        except Exception:
            return False
        return bool(self.candidates) or (self.kokoro_dir is not None and self.kokoro_dir.is_dir())

    def _ensure(self):
        if self.pipe is not None:
            return
        import openvino_genai as og
        CACHE_DIR.mkdir(exist_ok=True)
        t0 = time.time()
        errs = []
        for cand in self.candidates:
            try:
                self.pipe = og.Text2SpeechPipeline(str(cand), "NPU", CACHE_DIR=str(CACHE_DIR / "npu"))
                self.kind = "qwen"
                self.model_dir = cand
                self.load_s = time.time() - t0
                return
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{Path(cand).name}: {str(exc)[:200]}")
        if self.kokoro_dir and self.kokoro_dir.is_dir():
            try:
                self.pipe = og.Text2SpeechPipeline(str(self.kokoro_dir), "NPU", CACHE_DIR=str(CACHE_DIR / "npu_kokoro"))
                self.kind = "kokoro"
                self.load_s = time.time() - t0
                return
            except Exception as exc:  # noqa: BLE001
                errs.append(f"kokoro: {str(exc)[:200]}")
        self.load_err = " | ".join(errs)
        raise RuntimeError(f"NPU 模式加载失败: {self.load_err}")

    def describe(self):
        if self.kind == "kokoro":
            return "Kokoro-82M INT8 · OpenVINO NPU（Qwen3-TTS 在 NPU 上不可用，已回退）"
        if self.kind == "qwen":
            return f"Qwen3-TTS-1.7B CustomVoice · OpenVINO NPU · {Path(self.model_dir).name}"
        return "OpenVINO NPU（未加载）"

    def voices(self):
        if self.kind == "kokoro":
            return [(p.stem, "Kokoro") for p in sorted((self.kokoro_dir / "voices").glob("*.bin"))]
        return QWEN_VOICES

    def languages(self):
        if self.kind == "kokoro":
            return [(l, l) for l in KOKORO_LANGUAGES]
        return QWEN_LANGS

    def _kokoro_speaker(self, voice: str):
        import openvino as ov
        path = self.kokoro_dir / "voices" / f"{voice}.bin"
        if not path.exists():
            path = self.kokoro_dir / "voices" / "af_heart.bin"
        raw = np.fromfile(str(path), dtype=np.float32)
        return ov.Tensor(raw.reshape(-1, 1, 256))

    def synth(self, text, voice="serena", language="auto", instruct="", seed=None):
        with self.lock:
            self._ensure()
            t0 = time.time()
            if self.kind == "qwen":
                lang = OV_LANG_FULL.get(language) or ("chinese" if has_cjk(text) else "english")
                kwargs = {"speaker": voice, "language": lang}
                if instruct:
                    kwargs["instruct"] = instruct
                res = self.pipe.generate(text, **kwargs)
            else:
                lang = KOKORO_LANG_ALIASES.get((language or "").lower(), language or "en-us")
                if lang not in KOKORO_LANGUAGES:
                    lang = "en-us"
                spk = self._kokoro_speaker(voice)
                res = self.pipe.generate(text, spk, language=lang)
            dt = time.time() - t0
        sr = int(getattr(res, "output_sample_rate", 24000) or 24000)
        chunks = [np.asarray(s.data, dtype=np.float32).reshape(-1) for s in res.speeches]
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return {"audio": audio, "sr": sr, "time_s": round(dt, 2), "engine": self.describe(), "voice": voice}


class BackendManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.backends = {
            "openvino": OpenVINOBackend(cfg),
            "vulkan": VulkanBackend(cfg),
            "npu": NPUBackend(cfg),
        }
        self.locks = {k: threading.Lock() for k in self.backends}

    def get(self, mode):
        return self.backends.get(mode)

    def info(self):
        out = []
        for b in self.backends.values():
            out.append({
                "id": b.id, "label": b.label, "subtitle": b.subtitle,
                "available": bool(b.available()),
                "voices": [{"id": v, "desc": d} for v, d in b.voices()],
                "languages": [{"id": l, "label": n} for l, n in b.languages()],
            })
        return out

    def synthesize(self, text, mode="ov", voice=None, language="auto", instruct="", seed=None):
        mode = {"ov": "openvino", "openvino": "openvino", "vulkan": "vulkan", "npu": "npu"}.get(mode, mode)
        b = self.get(mode)
        if b is None:
            raise ValueError(f"未知模式: {mode}")
        if not b.available():
            raise RuntimeError(f"模式 {mode} 不可用（缺模型/依赖）")
        voice = voice or b.voices()[0][0]
        with self.locks[mode]:
            r = b.synth(text, voice=voice, language=language, instruct=instruct, seed=seed)
        return r


# ============================================================================
# Server
# ============================================================================

MANAGER: BackendManager | None = None
FFMPEG: str | None = None
_SAVE_LOCK = threading.Lock()


def _audio_headers(meta: dict) -> dict:
    return {
        "X-Engine": meta["engine"], "X-Mode": meta["mode"], "X-Voice": meta["voice"],
        "X-Duration-S": meta["duration_s"], "X-Time-S": meta["time_s"], "X-RTF": meta["rtf"],
        "Content-Disposition": f'inline; filename="{meta["file"]}"',
    }


def run_tts(p: dict):
    """合成并落盘。返回 (meta_dict, audio_bytes, content_type)。"""
    text = str(p.get("text") or p.get("input") or "").strip()
    if not text:
        raise ValueError("文本不能为空")
    if len(text) > 600:
        text = text[:600]
    raw_mode = str(p.get("mode") or "").strip().lower()
    if raw_mode:
        mode = {"ov": "openvino", "openvino": "openvino", "vulkan": "vulkan", "npu": "npu"}.get(raw_mode, "openvino")
    else:
        mode = MODEL_TO_MODE.get(str(p.get("model") or "qwen3-tts-openvino").strip().lower(), "openvino")
    voice = p.get("voice") or None
    if isinstance(voice, str):
        voice = OPENAI_VOICES.get(voice.strip().lower(), voice)
    language = str(p.get("language") or p.get("lang") or "auto")
    instruct = str(p.get("instruct") or p.get("instructions") or "").strip()
    seed = p.get("seed")
    try:
        seed = int(seed) if seed not in (None, "", "null") else None
    except (TypeError, ValueError):
        seed = None
    fmt = str(p.get("format") or p.get("response_format") or "mp3").lower()
    if fmt not in ("mp3", "wav"):
        fmt = "wav"
    t_wall = time.time()
    r = MANAGER.synthesize(text, mode=mode, voice=voice, language=language, instruct=instruct, seed=seed)
    audio, sr = r["audio"], int(r["sr"])
    if audio.size == 0:
        raise RuntimeError("模型没有返回音频")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    OUT_DIR.mkdir(exist_ok=True)
    with _SAVE_LOCK:
        wav_tmp = OUT_DIR / f"tmp_{stamp}_{os.getpid()}_{threading.get_ident()}.wav"
        write_wav(wav_tmp, audio, sr)
        base = f"tts_{stamp}_{mode}"
        ext = ".mp3" if (fmt == "mp3" and FFMPEG) else ".wav"
        name = base + ext
        i = 1
        while (OUT_DIR / name).exists():
            name = f"{base}_{i}{ext}"
            i += 1
        out_path = OUT_DIR / name
        if ext == ".mp3":
            if wav_to_mp3(wav_tmp, out_path, FFMPEG, MANAGER.cfg.get("mp3_bitrate", "96k")):
                try:
                    wav_tmp.unlink()
                except OSError:
                    pass
            else:
                ext = ".wav"
                name = base + ".wav"
                out_path = OUT_DIR / name
                shutil.move(str(wav_tmp), str(out_path))
        else:
            shutil.move(str(wav_tmp), str(out_path))
        data = out_path.read_bytes()
    dur = len(audio) / sr if sr else 0.0
    meta = {
        "ok": True, "url": "/output/" + urllib.parse.quote(name), "file": name,
        "format": ext[1:],
        "duration_s": round(dur, 2), "time_s": r["time_s"],
        "rtf": round(r["time_s"] / max(1e-6, dur), 2),
        "wall_s": round(time.time() - t_wall, 2),
        "engine": r["engine"], "mode": mode, "voice": r["voice"],
    }
    ctype = "audio/mpeg" if ext == ".mp3" else "audio/wav"
    return meta, data, ctype


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "tts-portable/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _file(self, path: Path, ctype):
        try:
            body = path.read_bytes()
        except OSError:
            return self._json({"ok": False, "error": "not found"}, 404)
        self._send(200, body, ctype)

    def do_OPTIONS(self):
        self._send(204, b"", "text/plain")

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            if u.path == "/api/info":
                return self._json({"ok": True, "modes": MANAGER.info(), "models": MODEL_IDS})
            if u.path == "/api/tts":
                if not (q.get("text") or q.get("input")):
                    return self._json({"ok": False, "error": "missing ?text="}, 400)
                keys = ("text", "input", "mode", "model", "voice", "lang", "language",
                        "instruct", "instructions", "seed", "format", "response_format")
                p = {k: q[k][0] for k in keys if k in q}
                meta, data, ctype = run_tts(p)
                return self._send(200, data, ctype, _audio_headers(meta))
            if u.path == "/v1/models":
                return self._json({"object": "list", "data": [
                    {"id": m, "object": "model", "owned_by": "tts-portable"} for m in MODEL_IDS
                ]})
            if u.path.startswith("/output/"):
                name = Path(urllib.parse.unquote(u.path)).name
                if name.lower().endswith((".mp3", ".wav")):
                    ct = "audio/mpeg" if name.lower().endswith(".mp3") else "audio/wav"
                    return self._file(OUT_DIR / name, ct)
            return self._json({"ok": False, "error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            if u.path.startswith("/v1/"):
                return self._json({"error": {"message": str(exc), "type": "invalid_request_error"}}, 400)
            return self._json({"ok": False, "error": str(exc)}, 400 if u.path == "/api/tts" else 500)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            p = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(p, dict):
                p = {}
        except Exception as exc:  # noqa: BLE001
            return self._json({"ok": False, "error": f"bad request: {exc}"}, 400)
        if u.path not in ("/api/tts", "/v1/audio/speech"):
            return self._json({"ok": False, "error": "not found"}, 404)
        try:
            meta, data, ctype = run_tts(p)
        except Exception as exc:  # noqa: BLE001
            if u.path == "/v1/audio/speech":
                return self._json({"error": {"message": str(exc), "type": "invalid_request_error"}}, 400)
            return self._json({"ok": False, "error": str(exc)}, 400)
        want_audio = (u.path == "/v1/audio/speech"
                      or q.get("response", [""])[0] == "audio"
                      or str(p.get("response") or "") == "audio")
        if want_audio:
            return self._send(200, data, ctype, _audio_headers(meta))
        return self._json(meta)


def serve(args):
    global MANAGER, FFMPEG
    cfg = load_config()
    MANAGER = BackendManager(cfg)
    FFMPEG = find_ffmpeg(cfg)
    OUT_DIR.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/"
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        print(f"[tts] 端口 {args.port} 无法监听: {exc}", flush=True)
        return 1
    srv.daemon_threads = True
    print(f"[tts] WebUI: {url}  (Ctrl+C 退出)", flush=True)
    for m in MANAGER.info():
        print(f"[tts]   {m['id']:<9} available={m['available']}  {m['subtitle']}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[tts] bye", flush=True)
    return 0


def say(args):
    global MANAGER, FFMPEG
    cfg = load_config()
    MANAGER = BackendManager(cfg)
    FFMPEG = find_ffmpeg(cfg)
    OUT_DIR.mkdir(exist_ok=True)
    mode = {"ov": "openvino", "openvino": "openvino", "vulkan": "vulkan", "npu": "npu"}.get(args.mode, args.mode)
    r = MANAGER.synthesize(args.text, mode=mode, voice=args.voice, language=args.lang,
                           instruct=args.instruct, seed=args.seed)
    audio, sr = r["audio"], int(r["sr"])
    out = Path(args.out or (OUT_DIR / f"tts_{time.strftime('%Y%m%d_%H%M%S')}_{mode}.mp3"))
    out.parent.mkdir(parents=True, exist_ok=True)
    wav_tmp = out.with_suffix(".wav")
    write_wav(wav_tmp, audio, sr)
    dur = len(audio) / sr if sr else 0
    if out.suffix.lower() == ".mp3" and FFMPEG:
        if wav_to_mp3(wav_tmp, out, FFMPEG, cfg.get("mp3_bitrate", "96k")):
            wav_tmp.unlink(missing_ok=True)
        else:
            out = wav_tmp
    else:
        out = wav_tmp
    print(f"[tts] mode={mode} voice={r['voice']} dur={dur:.2f}s synth={r['time_s']}s rtf={r['time_s']/max(1e-6,dur):.2f}", flush=True)
    print(f"[tts] engine: {r['engine']}", flush=True)
    print(f"[tts] saved: {out}", flush=True)
    return 0


def info(_args):
    cfg = load_config()
    mgr = BackendManager(cfg)
    print(f"ffmpeg: {find_ffmpeg(cfg)}")
    for m in mgr.info():
        print(f"{m['id']:<9} available={m['available']}  {m['subtitle']}")
        print(f"          voices={len(m['voices'])} languages={len(m['languages'])}")
        b = mgr.get(m['id'])
        try:
            print(f"          {b.describe()}")
        except Exception:
            pass
    return 0


def main():
    ap = argparse.ArgumentParser(description="TTS Portable — 核显 OpenVINO / 核显 Vulkan / NPU 三模式")
    sub = ap.add_subparsers(dest="cmd")

    s = sub.add_parser("serve", help="启动简约 WebUI")
    s.add_argument("--port", type=int, default=8780)
    s.add_argument("--open", dest="no_browser", action="store_false")
    s.add_argument("--no-browser", dest="no_browser", action="store_true")
    s.set_defaults(no_browser=True, func=serve)

    t = sub.add_parser("say", help="命令行合成一句话")
    t.add_argument("text")
    t.add_argument("--mode", default="ov", choices=["ov", "openvino", "vulkan", "npu"])
    t.add_argument("--voice", default=None)
    t.add_argument("--lang", default="auto")
    t.add_argument("--instruct", default="")
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("-o", "--out", default=None)
    t.set_defaults(func=say)

    i = sub.add_parser("info", help="查看三种模式可用性")
    i.set_defaults(func=info)

    args = ap.parse_args()
    if not getattr(args, "func", None):
        ap.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
