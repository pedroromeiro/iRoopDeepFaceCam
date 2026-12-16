# -*- coding: utf-8 -*-
"""
Real-time "deep voice" via Fish Audio TTS (https://api.fish.audio) + faster-whisper STT.

Pipeline (runs alongside iRoopDeepFaceCam, fully independent):
    mic -> VAD chunking -> faster-whisper (STT local, GPU int8/CPU)
        -> text queue -> Fish Audio TTS (model s1/s2-pro) -> MP3 -> speaker/virtual mic

Usage as CLI:
    python voice_fish.py --list-devices
    python voice_fish.py --input 11 --output 20            # live loop
    python voice_fish.py --speak "Olá! Isto é um teste."   # one-shot
Set the API key either via FISH_API_KEY env var or paste when asked.
"""

import argparse
import base64
import os
import queue
import sys
import threading
import time

# Windows consoles default to cp1252/cp850, which can't print emojis — force UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import requests
import sounddevice as sd

# Uma única sessão HTTP (keep-alive): economiza handshake TLS em TODA chamada
# de STT (Gemini), TTS (Fish) e tradução — ~0.3-0.5s por etapa.
_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "voice_fish/1.0"})

FISH_API_URL = "https://api.fish.audio/v1/tts"
SAMPLE_RATE = 16000          # STT input rate
TTS_RATE = 44100             # playback rate for Fish Audio files
SILENCE_DB = -35             # limiar de fala (menos sensível a ruído/fone vazando)
SILENCE_HANG_S = 0.65        # pausa que fecha a frase (era 1.00; 0.65 = +0.35s de agilidade)
MAX_CHUNK_S = 5              # force-flush em fala longa (era 8; frase começa a ser dita antes)
MIN_CHUNK_S = 0.40           # ignora estalos curtos (evita frases-fatia no meio)
BARGE_DB = -30               # barge-in: fala do usuário por cima do clone (interrupção)
BARGE_MS = 250               # fala contínua necessária p/ interromper o TTS
DEFAULT_LANGUAGE = "pt"      # pt-BR: STT e mensagens em português
API_KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "fish_api_key.txt")
GEMINI_KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "gemini_api_key.txt")
VOICE_ID_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "voice_id.txt")
LIVE_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "voice_live.log")
CHUNK_WAV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "voice_last_chunk.wav")


def _live_log(line: str) -> None:
    try:
        with open(LIVE_LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {line}\n")
    except Exception:
        pass
GEMINI_MODELS = ("gemini-3.1-flash-lite", "gemini-flash-lite-latest")
GEMINI_STT_MODEL = "gemini-3.1-flash-lite"


# --------------------------------------------------------------------------- #
#  Google Gemini (tradução ao vivo)
# --------------------------------------------------------------------------- #
def get_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key and os.path.exists(GEMINI_KEY_FILE):
        with open(GEMINI_KEY_FILE, encoding="utf-8") as f:
            key = f.read().strip()
    return key or None


def list_my_voices(api_key: str = None, limit: int = 50):
    """Lista as vozes clonadas do usuário na Fish Audio (título, id)."""
    api_key = api_key or get_api_key(None)
    r = requests.get("https://api.fish.audio/model",
                     params={"self": "true", "page_size": limit,
                             "page_number": 1},
                     headers={"Authorization": f"Bearer {api_key}"},
                     timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"Fish API {r.status_code}: {r.text[:150]}")
    items = r.json().get("items", [])
    return [(it.get("title") or "(sem nome)", it.get("_id"))
            for it in items if it.get("_id")]


def pick_voice(api_key: str) -> str:
    """Lista as vozes da conta Fish e deixa o usuário escolher uma."""
    try:
        voices = list_my_voices(api_key)
    except Exception as e:
        print(f"Erro ao listar vozes: {e}", file=sys.stderr)
        return ""
    if not voices:
        print("Nenhuma voz encontrada na conta Fish.", file=sys.stderr)
        return ""

    current = ""
    if os.path.exists(VOICE_ID_FILE):
        try:
            current = open(VOICE_ID_FILE, encoding="utf-8").read().strip()
        except Exception:
            current = ""

    print("\nVozes disponíveis:", file=sys.stderr)
    for i, (title, vid) in enumerate(voices, 1):
        mark = "   <-- atual" if vid == current else ""
        print(f"  {i:2d}. {title} — {vid}{mark}", file=sys.stderr)
    sys.stderr.write("\nNúmero da voz (Enter mantém a atual): ")
    sys.stderr.flush()
    try:
        choice = input().strip()
    except EOFError:
        choice = ""

    selected = ""
    if not choice:
        selected = current
    elif choice.isdigit() and 1 <= int(choice) <= len(voices):
        selected = voices[int(choice) - 1][1]

    if not selected:
        print("Escolha inválida; mantendo a configuração do .bat.", file=sys.stderr)
        return ""

    try:
        with open(VOICE_ID_FILE, "w", encoding="utf-8") as f:
            f.write(selected)
    except Exception:
        pass

    title = next((t for t, v in voices if v == selected), selected)
    print(f"Voz selecionada: {title} ({selected})", file=sys.stderr)
    # stdout: o .bat captura apenas esta linha
    print(selected)
    return selected


def translate_text(text: str, target: str = "en", api_key: str = None,
                   timeout=(4, 12)) -> str:
    """Traduz o texto para en/pt-BR/es via Gemini. Retorna o original se falhar."""
    api_key = api_key or get_gemini_key()
    if not api_key or not text.strip():
        return text
    lang_name = {"en": "English", "es": "Spanish",
                 "pt": "Brazilian Portuguese"}.get(target, target)
    prompt = (
        f'Translate the following spoken sentence into {lang_name}. '
        'Keep the same tone, register and punctuation. '
        'Output ONLY the translated sentence, no quotes, no explanations.\n\n'
        + text
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 512},
    }
    last_err = None
    for model in GEMINI_MODELS:
        try:
            r = _HTTP.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": api_key}, json=body, timeout=timeout)
            if r.status_code == 200:
                out = (r.json()["candidates"][0]["content"]["parts"][0]["text"]
                       .strip().strip('"').strip("'"))
                if out:
                    return out
                last_err = "resposta vazia"
            else:
                last_err = f"HTTP {r.status_code}"
                if r.status_code in (401, 403):
                    break          # chave inválida: nem tenta próximo modelo
        except Exception as e:
            last_err = str(e)
    print(f"[TRAD] falhou ({last_err}); mantendo texto original", file=sys.stderr)
    return text


def gemini_transcribe(wav_path: str, api_key: str = None,
                      model: str = GEMINI_STT_MODEL) -> str:
    """Transcreve um WAV curto usando o áudio do Gemini (Google)."""
    api_key = api_key or get_gemini_key()
    if not api_key or not os.path.exists(wav_path):
        return ""
    try:
        audio = base64.b64encode(open(wav_path, "rb").read()).decode("ascii")
        prompt = "Transcreva em português do Brasil. Só a transcrição, nada mais."
        body = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "audio/wav", "data": audio}},
                ]
            }],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 200},
        }
        r = _HTTP.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": api_key}, json=body, timeout=20,
        )
        if r.status_code != 200:
            print(f"[Gemini STT] HTTP {r.status_code}", file=sys.stderr)
            return ""
        data = r.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        text = text.strip().strip('"').strip("'").strip()
        for prefix in ("Transcrição:", "Transcricao:", "Texto:", "Resposta:"):
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()
        return text
    except Exception as e:
        print(f"[Gemini STT] falhou: {e}", file=sys.stderr)
        return ""


# --------------------------------------------------------------------------- #
#  Fisher: call Fish Audio and return raw audio bytes (mp3/wav)
# --------------------------------------------------------------------------- #
FISH_ASR_URL = "https://api.fish.audio/v1/asr"
FISH_ASR_MODEL = "transcribe-2-pro"   # sem esse header cai no transcribe-1, que ignora o idioma


def fish_transcribe(wav_path: str, api_key: str, lang: str = "pt") -> str:
    """Transcreve WAV com o ASR da Fish (mesma sessão/conexão do TTS).

    Usa `transcribe-2-pro` + dica de idioma (o modelo antigo detecta o idioma
    sozinho e erra — chegou a responder em francês com fala pt-BR). Se a
    resposta vier em outro idioma, devolvemos "" para o chamador cair no
    Gemini. ~1.0-1.4s aquecido vs ~2.0-4.4s do Gemini.
    """
    if not api_key or not os.path.exists(wav_path):
        return ""
    try:
        with open(wav_path, "rb") as f:
            r = _HTTP.post(
                FISH_ASR_URL,
                headers={"Authorization": f"Bearer {api_key}",
                         "model": FISH_ASR_MODEL},
                files={"audio": ("chunk.wav", f, "audio/wav")},
                data={"language": (lang or "pt").split("-")[0].lower(),
                      "tag_audio_events": "false", "diarize": "false"},
                timeout=30,
            )
        if r.status_code != 200:
            print(f"[Fish ASR] HTTP {r.status_code}", file=sys.stderr)
            return ""
        j = r.json()
        text = (j.get("text") or "").strip()
        code = (j.get("language_code") or "").lower()
        # ASR detectou outro idioma? -> deixa o Gemini (preciso) assumir.
        if text and code and code != (lang or "pt").split("-")[0].lower():
            print(f"[Fish ASR] idioma detectado {code} != {lang}; descartando")
            return ""
        return text
    except Exception as e:
        print(f"[Fish ASR] falhou: {e}", file=sys.stderr)
        return ""


def _natural_ending(t: str) -> str:
    """Ponto final faz o TTS entonar como frase lida; sem ele, fala natural."""
    t = (t or "").strip()
    while t.endswith('.'):
        t = t[:-1].rstrip()
    return t


def fish_tts(text: str, api_key: str, model: str = "s2.1-pro-free",
             reference_id: str = None, bitrate: str = "128k",
             language: str = None) -> bytes:
    """Synthesize text with Fish Audio; returns raw MP3 file bytes."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "model": model or "s2.1-pro-free",
    }
    payload = {
        "text": text,
        "format": "mp3",
        "mp3_bitrate": 128,
        "latency": "low",          # menor latência possível
        "chunk_length": 100,       # chunks menores -> resposta começa antes
        "min_chunk_length": 0,
        "normalize": True,
        "prosody": {"speed": 1.0, "normalize_loudness": True},
    }
    if language:
        payload["language"] = language
    if reference_id:
        payload["reference_id"] = reference_id
    r = _HTTP.post(FISH_API_URL, headers=headers, json=payload, timeout=(5, 60))
    if r.status_code != 200:
        try:
            msg = r.json()
        except Exception:
            msg = r.text[:300]
        raise RuntimeError(f"Fish API {r.status_code}: {msg}")
    ct = r.headers.get("content-type", "")
    if "audio" not in ct:
        raise RuntimeError(f"Resposta inesperada da Fish ({ct}): {r.content[:200]!r}")
    return r.content


def fish_tts_stream_pcm(text: str, api_key: str, model: str = "s2.1-pro-free",
                        reference_id: str = None, sample_rate: int = 44100,
                        first_chunk_timeout: float = 8.0,
                        language: str = None):
    """Synthesize and yield raw PCM int16 mono chunks as they arrive.

    Starts emitting audio ~1.2s after the request instead of waiting for the
    full file (~3.5s), which is what makes the live voice feel instant.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "model": model or "s2.1-pro-free",
    }
    payload = {
        "text": text,
        "format": "pcm",
        "sample_rate": sample_rate,     # 44100 é aceito pela API (PCM suporta <=44100)
        "latency": "low",
        "chunk_length": 100,
        "min_chunk_length": 0,
        "normalize": True,
        "prosody": {"speed": 1.0, "normalize_loudness": True},
    }
    if language:
        payload["language"] = language
    if reference_id:
        payload["reference_id"] = reference_id
    r = _HTTP.post(FISH_API_URL, headers=headers, json=payload,
                      stream=True, timeout=(5, 60))
    if r.status_code != 200:
        try:
            msg = r.json()
        except Exception:
            msg = r.text[:300]
        raise RuntimeError(f"Fish API {r.status_code}: {msg}")
    ct = r.headers.get("content-type", "")
    if "audio" not in ct:
        raise RuntimeError(f"Resposta inesperada da Fish ({ct}): {r.content[:200]!r}")
    deadline = time.time() + first_chunk_timeout
    got_any = False
    for chunk in r.iter_content(chunk_size=8192):
        if not chunk:
            continue
        got_any = True
        yield chunk
        if not got_any and time.time() > deadline:
            raise RuntimeError("Fish API não enviou áudio a tempo")


def _stream_resampler(src_rate):
    """Resample streaming f32 blocks para uma taxa-alvo mantendo estado."""
    carry = np.empty(0, dtype=np.float32)

    def push(samples, dst_rate):
        nonlocal carry
        data = np.concatenate([carry, samples])
        if len(data) < 2:
            carry = data
            return None
        block, carry = data[:-1], data[-1:]
        if dst_rate == int(src_rate):
            return block
        n_dst = int(round(len(block) * dst_rate / src_rate))
        if n_dst <= 0:
            return None
        xs = np.linspace(0, len(block) - 1, n_dst)
        return np.interp(xs, np.arange(len(block)), block).astype(np.float32)

    def flush(dst_rate):
        nonlocal carry
        if len(carry) == 0 or dst_rate == int(src_rate):
            carry = np.empty(0, dtype=np.float32)
            return None
        res = np.interp(np.linspace(0, 0, max(1, int(dst_rate / src_rate))),
                        np.arange(1), carry).astype(np.float32)
        carry = np.empty(0, dtype=np.float32)
        return res

    return push, flush


# Streams de saída persistentes: reabrir CABLE/fones custa ~0.1-0.3s por frase;
# abrimos uma vez e mantemos quentes entre falas.
_OUT_STREAMS = {}


def _get_out_stream(dev, rate):
    key = (dev, int(rate))
    st = _OUT_STREAMS.get(key)
    if st is None:
        st = sd.RawOutputStream(samplerate=int(rate), channels=1,
                                dtype='int16', device=dev)
        st.start()
        _OUT_STREAMS[key] = st
    return st


def _drop_out_stream(st, key=None):
    try:
        st.stop(); st.close()
    except Exception:
        pass
    if key is not None:
        _OUT_STREAMS.pop(key, None)


def play_pcm_stream(chunk_iter, device, rate=44100, monitor_device=None,
                    chunk_bytes=4096, barge_ev=None):
    """Play int16 mono PCM stream through one or two output devices in realtime.

    Negocia automaticamente a taxa de amostragem de cada dispositivo
    (ex.: Voicemeeter roda a 48 kHz) e reamostra sem cortar o streaming.
    Os streams ficam abertos entre falas (menos latência). Se ``barge_ev``
    for acionado, o áudio restante é descartado na hora (interrupção).
    """
    def _dev_rate(dev):
        try:
            return int(sd.query_devices(dev)['default_samplerate'])
        except Exception:
            return int(rate)

    out_rate = _dev_rate(device)
    mon_rate = _dev_rate(monitor_device) if monitor_device is not None else None

    out_key = (device, out_rate)
    mon_key = (monitor_device, mon_rate) if monitor_device is not None else None
    out = _get_out_stream(device, out_rate)
    mon = None
    if monitor_device is not None and monitor_device != device:
        try:
            mon = _get_out_stream(monitor_device, mon_rate)
        except Exception:
            mon = None

    push_out, flush_out = _stream_resampler(rate)
    push_mon, flush_mon = _stream_resampler(rate)

    def write(s, block, key=None):
        if block is None or len(block) == 0:
            return
        pcm = (np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes()
        try:
            s.write(pcm)
        except Exception:
            if key is not None:
                try:
                    _drop_out_stream(s, key)
                    _get_out_stream(*key).write(pcm)
                except Exception:
                    pass

    barge = False
    remainder = b''
    try:
        for chunk in chunk_iter:
            if barge_ev is not None and barge_ev.is_set():
                barge = True
                break
            data = remainder + chunk
            if len(data) % 2:                 # PCM int16 = 2 bytes/sample
                remainder = data[-1:]
                data = data[:-1]
            else:
                remainder = b''
            if not data:
                continue
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            write(out, push_out(samples, out_rate), out_key)
            if mon is not None:
                write(mon, push_mon(samples, mon_rate), mon_key)
        if not barge:
            if remainder:
                samples = np.frombuffer(remainder + b'\x00', dtype=np.int16).astype(np.float32) / 32768.0
                write(out, push_out(samples, out_rate), out_key)
            write(out, flush_out(out_rate), out_key)
            if mon is not None:
                write(mon, flush_mon(mon_rate), mon_key)
    finally:
        if barge:
            # interrupção: descarta o que está no buffer dos devices AGORA
            for s, key in ((out, out_key), (mon, mon_key)):
                if s is None:
                    continue
                try:
                    s.abort(); s.start()
                except Exception:
                    _drop_out_stream(s, key)


def play_bytes(data: bytes, device, rate=TTS_RATE, monitor_device=None):
    """Play mp3/wav bytes through the chosen output device.

    Uses ffmpeg (already installed system-wide) to decode into PCM WAV,
    then plays raw samples with sounddevice -- simple, zero heavy deps.
    If monitor_device is given, plays a copy there too (e.g. fones while
    the main device feeds Voicemeeter/Discord).
    """
    import subprocess, tempfile, wave, shutil
    tmpdir = tempfile.mkdtemp(prefix="fishvox_")
    try:
        src = os.path.join(tmpdir, "in.bin")
        dst = os.path.join(tmpdir, "out.wav")
        with open(src, "wb") as f:
            f.write(data)
        ff = shutil.which("ffmpeg") or "ffmpeg"
        p = subprocess.run([ff, "-hide_banner", "-loglevel", "error",
                            "-i", src, "-ar", str(rate), "-ac", "1", dst],
                           capture_output=True)
        if p.returncode != 0:
            raise RuntimeError("ffmpeg falhou: " + p.stderr.decode(errors="ignore")[:200])
        with wave.open(dst, "rb") as w:
            frames = w.readframes(w.getnframes())
            nch, sw, wrate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:  # assume 16-bit anyway
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1:
            arr = arr.reshape(-1, nch).mean(axis=1)
        # usa o mesmo caminho de streaming (com reamostragem automática por device)
        pcm16 = (np.clip(arr, -1, 1) * 32767).astype(np.int16).tobytes()
        play_pcm_stream(iter([pcm16]), device, rate=wrate,
                        monitor_device=monitor_device)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# --------------------------------------------------------------------------- #
#  Live loop: mic -> STT -> TTS
# --------------------------------------------------------------------------- #
class VoiceLoop:
    def __init__(self, whisper, api_key, model="s2.1-pro-free",
                 reference_id=None, in_dev=None, out_dev=None,
                 tts_rate=TTS_RATE, echo_text=True, monitor_dev=None,
                 translate_target=None, gemini_key=None, stt_engine="hybrid"):
        self.whisper = whisper
        self.stt_engine = stt_engine
        self.api_key = api_key
        self.model = model
        self.reference_id = reference_id
        self.in_dev = in_dev
        self.out_dev = out_dev
        self.tts_rate = tts_rate
        self.echo_text = echo_text
        self.monitor_dev = monitor_dev   # fones p/ você ouvir enquanto Discord recebe
        self.stt_beam_size = 5           # ajustado pelo voice_bridge (GPU=5, CPU=2)
        self.translate_target = translate_target   # 'en'/'es'/None
        self.gemini_key = gemini_key
        self.language = DEFAULT_LANGUAGE           # sobrescrito em run()
        self._stop = threading.Event()
        self.sentence_q = queue.Queue(maxsize=4)
        self._audio_q = queue.Queue(maxsize=16)   # chunks brutos -> thread STT
        self._last_spoken = ('', time.time())      # (texto, ts) p/ dedup/eco
        self._playing = False                      # true enquanto TTS toca
        self._playing_text = ''                    # frase em curso no TTS
        self._barge_ev = threading.Event()         # interrupção por fala do usuário
        self.barge_enabled = True

    def _dedup_check(self, text: str) -> bool:
        """Retorna True se o texto for eco/repetição imediata da última fala."""
        last, ts = self._last_spoken
        now = time.time()
        # mesma frase dita dentro de 2.5s = eco do próprio TTS vindo pro mic
        if last and text.strip().lower() == last.strip().lower() and (now - ts) < 2.5:
            self._last_spoken = ('', 0.0)
            return True
        return False

    def stop(self):
        """Desliga o loop de captura (fecha o microfone)."""
        self._stop.set()

    def _stt_flush(self, chunk: np.ndarray):
        """Transcribe an utterance and enqueue it for the TTS thread."""
        t0 = time.time()
        try:
            import wave as _wave

            pcm = (np.clip(chunk, -1, 1) * 32767).astype(np.int16).tobytes()
            with _wave.open(CHUNK_WAV, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm)
            _live_log("CHUNK: voice_last_chunk.wav")
        except Exception as e:
            _live_log(f"CHUNK falhou: {e}")
        text = ""
        w_text = ""
        stt_label = "Whisper"
        mode = getattr(self, "stt_engine", "hybrid")
        gemini_key = getattr(self, "gemini_key", None)

        def _run_whisper():
            """Whisper local. Rápido (~0.3s) mas `small` alucina frases em
            outros idiomas em áudio curto/ruído — usar só como último recurso."""
            segs = []
            w = ""
            try:
                s, info = self.whisper.transcribe(
                    chunk.astype(np.float32), language=self.language,
                    condition_on_previous_text=False,
                    vad_filter=dict(min_silence_duration_ms=250,
                                   speech_pad_ms=120),
                    # parâmetros calibrados pt-BR (evita "invenção" e cortes no meio)
                    beam_size=getattr(self, 'stt_beam_size', 5),
                    best_of=3,
                    temperature=0.0,
                    no_speech_threshold=0.6,
                    compression_ratio_threshold=2.6,
                    word_timestamps=False,
                    log_prob_threshold=-0.9,
                )
                segs = list(s)
                w = " ".join(x.text.strip() for x in segs).strip()
            except Exception as e:
                print(f"[STT] erro: {e}", file=sys.stderr)
            conf = False
            if w and len(w) >= 2 and any(c.isalpha() for c in w):
                try:
                    avg_lp = sum(x.avg_logprob for x in segs) / max(1, len(segs))
                    nsp = max(x.no_speech_prob for x in segs)
                    conf = avg_lp >= -0.55 and nsp <= 0.5
                except Exception:
                    conf = False
            return w, conf

        if mode == "whisper" or (mode == "gemini" and not gemini_key):
            w_text, _ = _run_whisper()

        if mode == "fish":
            text = fish_transcribe(CHUNK_WAV, self.api_key, self.language)
            stt_label = "Fish"
            if not text and gemini_key:
                text, stt_label = gemini_transcribe(CHUNK_WAV, gemini_key), "Gemini"
            if not text:
                if not w_text:
                    w_text, _ = _run_whisper()
                text, stt_label = w_text, "Whisper"
        elif mode == "gemini" and gemini_key:
            text = gemini_transcribe(CHUNK_WAV, gemini_key)
            stt_label = "Gemini"
            if not text:
                if not w_text:
                    w_text, _ = _run_whisper()
                text, stt_label = w_text, "Whisper"   # fallback local
        elif mode == "hybrid":
            # 1º Fish ASR (preciso, ~1s, mesma conexão do TTS)
            # 2º Gemini (âncora de precisão)
            # 3º Whisper local só se a rede inteira cair
            g = fish_transcribe(CHUNK_WAV, self.api_key, self.language)
            if g:
                text, stt_label = g, "Fish"
            else:
                g = gemini_transcribe(CHUNK_WAV, gemini_key) if gemini_key else ""
                if g:
                    text, stt_label = g, "Gemini"
                else:
                    if not w_text:
                        w_text, _ = _run_whisper()
                    text = w_text          # offline: melhor que descartar
        else:
            if not w_text:
                w_text, _ = _run_whisper()
            text = w_text
        if not text:
            return
        # strip ghost/short hallucinations common on silence
        if len(text) < 2 and not any(c.isalpha() for c in text):
            return
        # Tira legendas fantasma clássicas do whisper em silêncio/ruído,
        # inclusive pedaços de prompt que o modelo costuma "cuspir"
        ghosts = ('obrigado por assistir', 'obrigado por ter assistido',
                  'legendas por', 'legendas pela comunidade', 'amara.org',
                  'inscritos', 'subscribe',
                  'transcrição fiel', 'literal do áudio',
                  'não resuma', 'não resumas', 'não interprete',
                  'não interprète', 'português do brasil nativo')
        low = text.lower()
        for g in ghosts:
            if g in low:
                print(f'[STT] ignorada legenda-fantasma: "{text}"')
                return
        # eco do próprio TTS (vozes dos fones voltando pro mic)?
        if self._dedup_check(text):
            print(f'[ECO] repetição da última frase ignorada: "{text}"')
            return
        print(f"🗣  Você: {text}   [STT {stt_label} {time.time()-t0:.2f}s]")
        _live_log(f"STT({stt_label}): {text}")
        # marca esta frase como a mais recente (p/ detectar o eco dela depois)
        self._last_spoken = (text, time.time())
        # PÓS-PROCESSAMENTO DE PONTUAÇÃO INTERROGATIVA (pt-BR):
        # o whisper às vezes perde o "?" de perguntas quando a frase é curta
        # ou a entonação não sobe bem no fim. Detectamos padrões interrogativos
        # e restauramos a interrogação pro TTS entonar corretamente.
        # REGRA: apenas palavras interrogativas EXPLICITAS, preferencialmente
        # NO INICIO da frase (afirmativas do meio não contam, senão vira tudo "?").
        INICIO_INTERROG = (
            'o que', 'oque', 'qual', 'quais', 'quem', 'como é que', 'como',
            'quando', 'onde', 'aonde', 'cadê', 'cade', 'porque', 'por que',
            'pq', 'quantos', 'quantas', 'quanto', 'quanta', 'será que',
            ' sera que', 'vocẽ quer', 'você quer', 'voce quer', 'vc quer',
            'vc tá bem', 'você tá bem', 'está certo', 'tá certo',
            'tem como', 'dá pra', 'posso', 'podemos', 'consegue',
            'sabe se', 'é verdade', 'vale a'
        )
        # "porque" ambíguo (conjunção OU pergunta) só vale como pergunta se
        # a oração que o segue for curta: "Porque demorou tanto?" sim;
        # "...planta, porque eu vou trocar a live" não.
        AMBIGUAS = ('porque', 'por que')
        MEIO_FINAL_INTERROG = ('né', 'tá ligado', 'hein', 'ou não', 'viu')
        texto_final = text.rstrip(' .!?,;:—-')
        if not text.rstrip().endswith('?'):
            low_t = (' ' + texto_final.lower() + ' ')

            # pré-cálculos usados pelos critérios abaixo
            muitas_palavras = len(texto_final.split()) > 14
            ultima_oracao = texto_final.rsplit(',', 1)[-1].strip().lower()
            ultima_curta = len(ultima_oracao.split()) <= 8
            ultima_eh_interrog = any(ultima_oracao.startswith(p)
                                      for p in INICIO_INTERROG) and ultima_curta
            # 1) começa com palavra interrogativa -> pergunta
            inicia_com = any(low_t.startswith(' ' + p)
                             for p in INICIO_INTERROG)
            # 1b) palavras AMBÍGUAS ("porque") só contam como pergunta se a
            #     frase INTEIRA for curta; no meio de frase é conjunção:
            #     "Porque demorou tanto?" É pergunta (3 palavras);
            #     "Ou já planta, porque eu vou trocar a live" NÃO é (8+).
            total_palavras = len(texto_final.split())
            if inicia_com and total_palavras > 7:
                # remove ambíguas da decisão de "inicia com interrogativa"
                inicia_pura = low_t.lstrip()
                eh_sozinha_ambigua = False
                for amb in AMBIGUAS:
                    if inicia_pura == amb or inicia_pura.startswith(amb + ' '):
                        eh_sozinha_ambigua = True
                        break
                if eh_sozinha_ambigua and not ultima_eh_interrog:
                    inicia_com = False
            # 2) termina com tag question ("né?", "tá ligado?", "hein?")
            # só vale se já existir "?" implícito pela construção
            termina_tag = any((' ' + p + '? ') in low_t or low_t.endswith(' ' + p + '?')
                              for p in MEIO_FINAL_INTERROG) and False
            if (inicia_com and not muitas_palavras) or \
               (ultima_eh_interrog and not muitas_palavras):
                text = texto_final + '?'
                print(f'❓ correção de entonação interrogativa -> "{text}"')
        # SUPRESSÃO DE LOOP: enquanto o TTS toca, ignoramos transcrições novas
        # que sejam prefixo/sufixo da frase em curso (eco atrasado do CABLE).
        if getattr(self, '_playing', False):
            cur = self._playing_text or ''
            if cur and (cur.startswith(text[:max(8, len(cur)//3)]) or
                        text.startswith(cur[:max(8, len(cur)//3)]) or
                        cur == text):
                print(f'[LOOP] eco do TTS em curso descartado: "{text}"')
                return
        # Tradução ao vivo (opcional): traduz antes de sintetizar
        target = getattr(self, 'translate_target', None)
        if target:
            translated = translate_text(text, target, getattr(self, 'gemini_key', None))
            if translated and translated != text:
                print(f"🌐 {'EN' if target == 'en' else 'ES'}: {translated}")
                text = translated
        try:
            self.sentence_q.put_nowait(text)
        except queue.Full:
            pass  # drop if TTS can't keep up — realtime over completeness

    def _tts_worker(self, stop_ev: threading.Event):
        while not stop_ev.is_set():
            try:
                text = self.sentence_q.get(timeout=0.25)
            except queue.Empty:
                continue
            t0 = time.time()
            tts_lang = getattr(self, 'translate_target', None) or 'pt'
            # texto p/ síntese sem ponto final (entonação de conversa, e o
            # 1º áudio da Fish chega ~3x mais rápido)
            tts_text = _natural_ending(text) or text
            _TTS_MARK = t0
            # marca que o TTS começou a falar (supressão de loop de eco)
            self._playing = True
            self._playing_text = text
            _live_log(f"TTS: {tts_text}")
            try:
                self._barge_ev.clear()
                pcm_iter = fish_tts_stream_pcm(
                    tts_text, self.api_key, self.model, self.reference_id,
                    sample_rate=44100, language=tts_lang)

                def _timed(iterable):
                    first = [True]
                    base = _TTS_MARK
                    def gen():
                        for c in iterable:
                            if first[0]:
                                print(f"🔊 TTS 1º áudio: {time.time()-base:.2f}s | "
                                      f"{text[:60]}", file=sys.stdout)
                                first[0] = False
                            yield c
                    return gen()
                play_pcm_stream(_timed(pcm_iter), self.out_dev, 44100,
                                monitor_device=self.monitor_dev,
                                barge_ev=self._barge_ev)
                if self._barge_ev.is_set():
                    print('✋ fala interrompida (você falou por cima)')
                    _live_log("BARGE: interrompido pelo usuário")
                self._playing = False
                continue
            except Exception as e:
                print(f"[TTS-stream] falhou ({e}); caindo p/ modo arquivo",
                      file=sys.stderr)
            # fallback: modo não-streaming (mp3 + ffmpeg)
            data = None
            for attempt in range(3):
                try:
                    data = fish_tts(tts_text, self.api_key, self.model,
                                    self.reference_id, language=tts_lang)
                    break
                except RuntimeError as e:
                    wait = 1.5 * (attempt + 1)
                    print(f"[TTS] {e} — nova tentativa em {wait:.0f}s",
                          file=sys.stderr)
                    if stop_ev.wait(wait):
                        return
            if data is None:
                continue
            try:
                play_bytes(data, self.out_dev, self.tts_rate,
                           monitor_device=self.monitor_dev)
            except Exception as e:
                print(f"[PLAY] {e}", file=sys.stderr)
            finally:
                self._playing = False

    def _pick_input_format(self):
        """Acha taxa de amostragem/canais que o microfone escolhido aceita.

        Prefere a taxa nativa do dispositivo (ex.: 44100 no MME fifine).
        """
        try:
            default_rate = int(sd.query_devices(self.in_dev)["default_samplerate"])
        except Exception:
            default_rate = SAMPLE_RATE
        rates = []
        for rate in (default_rate, SAMPLE_RATE, 32000, 44100, 48000):
            if rate not in rates:
                rates.append(rate)
        for rate in rates:
            for ch in (1, 2):
                try:
                    sd.check_input_settings(device=self.in_dev, channels=ch,
                                            samplerate=rate, dtype='float32')
                    return rate, ch
                except Exception:
                    continue
        raise RuntimeError(f'microfone #{self.in_dev} não aceita nenhum '
                           'formato testado (experimente outro Mic)')

    @staticmethod
    def _to_16k(chunk, src_rate):
        """Reamostra (linear) a fala capturada para 16 kHz, que o whisper quer."""
        if src_rate == SAMPLE_RATE or len(chunk) == 0:
            return chunk
        n = int(round(len(chunk) * SAMPLE_RATE / src_rate))
        return np.interp(np.linspace(0, len(chunk) - 1, n),
                         np.arange(len(chunk)), chunk).astype(np.float32)

    def run(self, language="pt"):
        self.language = language
        self._stop = threading.Event()      # permite desligar o deep voice de verdade
        stop_ev = self._stop
        tts_t = threading.Thread(target=self._tts_worker, args=(stop_ev,),
                                 daemon=True)
        tts_t.start()

        rate, channels = self._pick_input_format()
        _live_log(f"MIC {self.in_dev} {rate}Hz {channels}ch")

        ring = []                       # buffered utterance samples
        triggered = False
        silent_for = 0.0
        spoke_for = 0.0
        barge_ms = 0.0                  # fala contínua acumulada p/ barge-in

        # ---- thread STT: consome chunks p/ NÃO bloquear o callback do mic ----
        def stt_worker():
            while not stop_ev.is_set():
                try:
                    chunk = self._audio_q.get(timeout=0.25)
                except queue.Empty:
                    continue
                try:
                    self._stt_flush(chunk)
                except Exception as e:
                    print(f"[STT-thread] {e}", file=sys.stderr)
        stt_t = threading.Thread(target=stt_worker, daemon=True)
        stt_t.start()

        # Supressão de eco próprio: se um chunk novo chegar enquanto o TTS toca,
        # e a transcrição dele sair ~igual à última frase sintetizada (vindo dos
        # fones pro mic), descartamos a repetição.
        last_spoken = ['', 0.0]

        def cb(indata, frames, t, status):
            nonlocal triggered, silent_for, spoke_for, barge_ms
            mono = indata[:, 0] if indata.ndim > 1 else indata
            rms = float(np.sqrt(np.mean(mono ** 2)))
            db = 20 * np.log10(rms + 1e-9)
            dt = frames / rate
            # Barge-in: você falando por cima do clone interrompe o TTS na hora.
            if getattr(self, 'barge_enabled', False) and self._playing \
                    and not self._barge_ev.is_set():
                if db >= BARGE_DB:
                    barge_ms += dt * 1000.0
                    if barge_ms >= BARGE_MS:
                        barge_ms = 0.0
                        self._barge_ev.set()
                        ring.clear(); triggered = False
                        silent_for = spoke_for = 0.0   # descarta áudio misturado
                        return
                else:
                    barge_ms = max(0.0, barge_ms - dt * 1000.0)
            elif not self._playing:
                barge_ms = 0.0
            if db >= SILENCE_DB:                       # speech detected
                if not triggered:
                    print("🎙 ...gravando frase")
                triggered, silent_for, spoke_for = True, 0.0, spoke_for + dt
                ring.append(mono.copy())
            elif triggered:                             # trailing silence
                ring.append(mono.copy())
                silent_for += dt
                total_s = sum(len(r) for r in ring) / rate
                if silent_for > SILENCE_HANG_S and total_s > MIN_CHUNK_S:
                    chunk = self._to_16k(np.concatenate(ring), rate)
                    ring.clear(); triggered = False; spoke_for = 0.0
                    try:
                        self._audio_q.put_nowait(chunk)   # assíncrono: mic nunca trava
                    except queue.Full:
                        pass  # já tem muito áudio pendente; descarta (realtime!)
                elif spoke_for + silent_for > MAX_CHUNK_S:     # too long
                    chunk = self._to_16k(np.concatenate(ring), rate)
                    ring.clear(); triggered = False; spoke_for = 0.0
                    try:
                        self._audio_q.put_nowait(chunk)
                    except queue.Full:
                        pass

        print(f"🎤 Microfone: dispositivo #{self.in_dev} "
              f"({rate} Hz, {channels} canal(is)) | "
              f"🔊 Saída de voz: dispositivo #{self.out_dev}")
        print('Fale! Frase fecha após ~0.65s de pausa; fale POR CIMA do clone para interromper.')
        print('(Ctrl+C para sair)\n')
        try:
            with sd.InputStream(device=self.in_dev, channels=channels,
                               samplerate=rate, blocksize=int(0.05 * rate),
                               callback=cb):
                while not stop_ev.is_set():
                    time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            stop_ev.set()
            tts_t.join(timeout=3)
            sd.stop()


def list_devices():
    print('\nENTRADAS (microfones):')
    seen = set()
    for i, d in enumerate(sd.query_devices()):
        nm = d['name']
        if d['max_input_channels'] > 0 and 'Mapeador' not in nm and 'Driver' not in nm:
            key = nm.split('(')[0].strip()
            if key in seen:
                continue
            seen.add(key)
            print(f'  IN  {i:2d}: {nm}  ({int(d["default_samplerate"])}Hz)')
    print('\nSAÍDAS (alto-falantes / mics virtuais):')
    seen = set()
    for i, d in enumerate(sd.query_devices()):
        nm = d['name']
        if d['max_output_channels'] > 0 and 'Input' not in nm and 'In ' not in nm:
            key = nm.split('(')[0].strip()
            if key in seen:
                continue
            seen.add(key)
            print(f'  OUT {i:2d}: {nm}  ({int(d["default_samplerate"])}Hz)')
    print()


def _trim_silence(x: np.ndarray, rate: int = 16000,
                  thresh_db: float = -45, pad_ms: int = 120) -> np.ndarray:
    """Corta silêncio do início/fim do chunk (menos upload, STT mais rápido)."""
    try:
        if len(x) < rate // 4:
            return x
        win = max(1, int(rate * 0.02))
        n = len(x) // win
        if n == 0:
            return x
        rms = np.sqrt(np.mean(x[:n * win].reshape(n, win) ** 2, axis=1))
        db = 20 * np.log10(rms + 1e-9)
        loud = np.where(db >= thresh_db)[0]
        if len(loud) == 0:
            return x
        pad = int(rate * pad_ms / 1000)
        a = max(0, int(loud[0]) * win - pad)
        b = min(len(x), (int(loud[-1]) + 1) * win + pad)
        return x[a:b]
    except Exception:
        return x


def get_api_key(args_key):
    key = args_key or os.environ.get("FISH_API_KEY")
    # chave salva localmente (ficar digitando toda hora chato)
    if not key and os.path.exists(API_KEY_FILE):
        with open(API_KEY_FILE, encoding="utf-8") as f:
            key = f.read().strip()
    while not key:
        print("Cole sua API key da Fish Audio (Profile → API Keys no site):")
        key = input("  > ").strip()
        if key:
            with open(API_KEY_FILE, "w", encoding="utf-8") as f:
                f.write(key)
            print(f"  ✓ chave salva em {os.path.basename(API_KEY_FILE)} (apague o arquivo pra trocar)")
    return key


def _ensure_single_instance(port: int = 58701) -> None:
    """Impede dois voice_fish ao mesmo tempo (áudio dobrado no CABLE)."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", port))
        s.listen(1)
        # guarda a referência viva no módulo (morre junto com o processo)
        globals()["_INSTANCE_LOCK_SOCKET"] = s
    except OSError:
        sys.exit("Já existe um voice_fish rodando — feche a janela da voz "
                 "antes de iniciar outra (ou o áudio sai dobrado/cortado).")


def main():
    global SILENCE_HANG_S
    ap = argparse.ArgumentParser(description='Deep voice em tempo real (Fish Audio + Whisper)')
    ap.add_argument('--list-devices', action='store_true')
    ap.add_argument('--speak', metavar='TEXTO', help='fala o texto uma vez e sai')
    ap.add_argument('--input', '-i', type=int, default=None, help='índice do microfone (--list-devices)')
    ap.add_argument('--output', '-o', type=int, default=None, help='índice da saída de áudio')
    ap.add_argument('--model', '-m', default='s2.1-pro-free',
                   help='modelo Fish: s2.1-pro-free | s1.1-pro | etc')
    ap.add_argument('--voice', '-v', default=os.environ.get('FISH_VOICE_ID'),
                   help='ID de voz clonada na Fish Audio (página da voz → Reference_ID)')
    ap.add_argument('--lang', '-l', default=DEFAULT_LANGUAGE,
                   help='idioma do STT (pt = português-BR; pt/en/es...)')
    ap.add_argument('--key', '-k', default=os.environ.get('FISH_API_KEY'),
                   help='API key da Fish Audio (se não passar, pede e salva em fish_api_key.txt)')
    ap.add_argument('--whisper-model', default='small',
                   help='small/base/medium/large-v3 (small já fica ótimo em pt)')
    ap.add_argument('--stt', choices=('hybrid', 'fish', 'gemini', 'whisper'), default='hybrid',
                    help='Transcricao: hybrid (whisper->fish ASR->gemini), fish, gemini ou whisper')
    ap.add_argument('--hang', type=float, default=SILENCE_HANG_S,
                    help='segundos de silencio que fecham a frase (padrao 0.65)')
    ap.add_argument('--no-barge', action='store_true',
                    help='desliga a interrupcao por fala (barge-in)')
    ap.add_argument('--pick-voice', action='store_true',
                    help='lista as vozes da conta Fish e permite escolher')
    args = ap.parse_args()

    SILENCE_HANG_S = max(0.3, min(1.5, args.hang))

    if args.pick_voice:
        api_key = get_api_key(args.key)
        pick_voice(api_key)
        return

    if args.list_devices:
        list_devices(); return

    api_key = get_api_key(args.key)

    if args.speak:
        data = fish_tts(args.speak, api_key, args.model, args.voice)
        play_bytes(data, args.output if args.output is not None else sd.default.device[1])
        print('✓ reproduzido'); return

    # -------- live mode --------
    _ensure_single_instance()
    print(f'Carregando faster-whisper "{args.whisper_model}" (CPU int8)...')
    from faster_whisper import WhisperModel
    whisper = WhisperModel(args.whisper_model, device='cpu', compute_type='int8')

    in_dev = args.input
    if in_dev is None:
        # pick best guess: prefer dedicated USB/mic devices
        for idx, d in enumerate(sd.query_devices()):
            nm = d['name']
            if d['max_input_channels'] > 0 and any(k.lower() in nm.lower()
                    for k in ('fifine', 'usb 2.0 cam', 'microfone (usb',
                              'headset')) \
                    and 'Mapeador' not in nm and 'Driver' not in nm:
                in_dev = idx; break
        if in_dev is None:
            list_devices(); sys.exit('Escolha o microfone com --input N e rode de novo.')

    out_dev = args.output
    if out_dev is None:
        out_dev = sd.default.device[1]

    vl = VoiceLoop(whisper, api_key, args.model, args.voice,
                   in_dev, out_dev,
                   gemini_key=get_gemini_key(),
                   stt_engine=args.stt)
    vl.barge_enabled = not args.no_barge
    try:
        vl.run(language=args.lang)
    except Exception as e:
        sys.exit(f'\nErro: {e}\nDica: use --list-devices e passe índices válidos.')


if __name__ == '__main__':
    main()
