# -*- coding: utf-8 -*-
"""
Integração do deep voice (voice_fish.py) com a GUI do iRoopDeepFaceCam.

Um único switch 'DEEP VOICE (voz escolhida)' na janela principal liga o
pipeline mic -> whisper -> Fish Audio (voz clonada) enquanto a facecam roda.
"""

import os
import threading

import modules.globals as g

_voice_thread = None
_voice_loop = None

VOICE_ID_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'voice_id.txt')
MIC_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'voice_mic.txt')
OUT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'voice_out.txt')


def _device_name(idx, kind):
    try:
        import sounddevice as sd
        return sd.query_devices(int(idx))['name']
    except Exception:
        return ''


def _store_device(path, idx, kind):
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"{int(idx)}|{_device_name(idx, kind)}")
    except Exception:
        pass


def _load_device(path, kind):
    """Lê o device salvo (idx|nome); valida e reencontra por nome se o índice mudou."""
    try:
        if not os.path.exists(path):
            return None
        raw = open(path, encoding='utf-8').read().strip()
        idx_s, _, name = raw.partition('|')
        idx = int(idx_s)
        import sounddevice as sd
        devs = sd.query_devices()
        ch = 'max_input_channels' if kind == 'in' else 'max_output_channels'
        if 0 <= idx < len(devs) and devs[idx][ch] > 0 and \
                (not name or name == devs[idx]['name']):
            return idx
        if name:
            for i, d in enumerate(devs):
                if d[ch] > 0 and (d['name'] == name or name in d['name']):
                    return i
    except Exception:
        pass
    return None


def get_output_device():
    """Índice da saída de voz: prioriza voice_out.txt (salvo pela GUI)."""
    idx = _load_device(OUT_FILE, 'out')
    if idx is not None:
        g.voice_output_device = idx
        return idx
    return g.voice_output_device


def set_output_device(idx: int):
    """Troca a saída de voz (Voicemeeter, CABLE, fones...) em tempo real."""
    g.voice_output_device = int(idx)
    _store_device(OUT_FILE, idx, 'out')
    if _voice_loop is not None:
        _voice_loop.out_dev = int(idx)
    print(f'[deep-voice] saída de voz alterada para o dispositivo #{idx}')


def get_input_device():
    """Índice do microfone: prioriza voice_mic.txt (salvo pela GUI)."""
    idx = _load_device(MIC_FILE, 'in')
    if idx is not None:
        g.voice_input_device = idx
        return idx
    return g.voice_input_device


def set_input_device(idx: int):
    """Troca o microfone do deep voice em tempo real (reinicia a captura)."""
    g.voice_input_device = int(idx)
    _store_device(MIC_FILE, idx, 'in')
    running = _voice_thread is not None and _voice_thread.is_alive()
    if running:
        disable_deep_voice()
        t = threading.Timer(1.2, enable_deep_voice)
        t.daemon = True
        t.start()
    print(f'[deep-voice] microfone alterado para o dispositivo #{idx}'
          + (' (reiniciando captura...)' if running else ''))


def load_voice_id() -> str:
    """ID da voz: prioriza voice_id.txt (salvo pela GUI), senão globals."""
    try:
        if os.path.exists(VOICE_ID_FILE):
            with open(VOICE_ID_FILE, encoding='utf-8') as f:
                vid = f.read().strip()
            if vid:
                g.voice_reference_id = vid
                return vid
    except Exception:
        pass
    return g.voice_reference_id


def set_voice_reference(ref_id: str):
    """Aplica um novo ID de voz na hora (loop em execução) e persiste."""
    ref_id = (ref_id or '').strip()
    if not ref_id:
        return
    g.voice_reference_id = ref_id
    if _voice_loop is not None:
        _voice_loop.reference_id = ref_id
    try:
        with open(VOICE_ID_FILE, 'w', encoding='utf-8') as f:
            f.write(ref_id)
    except Exception:
        pass
    print(f'[deep-voice] voz atualizada: {ref_id}')


def _load_loop():
    # imports pesados ficam só aqui dentro pra não travar a inicialização da GUI
    import sys, os
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    from faster_whisper import WhisperModel
    from voice_fish import VoiceLoop, get_api_key, get_gemini_key

    api_key = get_api_key(None)
    gemini_key = get_gemini_key()
    # large-v3 em CUDA: ~0.15s por frase e precisão bem superior ao medium
    # no português falado informal. Se a GPU não aguentar, cai pro CPU.
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS', '1')
    try:
        whisper = WhisperModel('large-v3', device='cuda',
                               compute_type='int8_float16')
        beam = 5
        print('[deep-voice] whisper large-v3 rodando em GPU (CUDA)')
    except Exception as e:
        print(f'[deep-voice] CUDA indisponível ({e}); usando CPU int8')
        whisper = WhisperModel('medium', device='cpu', compute_type='int8')
        beam = 2   # CPU: reduz p/ manter latência baixa
    loop = VoiceLoop(whisper, api_key,
                     model='s2.1-pro-free',
                     reference_id=load_voice_id(),
                     in_dev=get_input_device(),
                     out_dev=get_output_device(),
                     monitor_dev=getattr(g, 'voice_monitor_device', None),
                     translate_target=(getattr(g, 'voice_translate_to', '') or None),
                     gemini_key=gemini_key)
    loop.stt_beam_size = beam
    return loop


def set_translation_target(target: str):
    """Atualiza o idioma-alvo da tradução ao vivo ('' = desligado)."""
    g.voice_translate_to = target or ''
    if _voice_loop is not None:
        _voice_loop.translate_target = target or None
    print(f"[deep-voice] traducao: {'pt -> ' + target if target else 'desligada'}")


def enable_deep_voice():
    global _voice_thread, _voice_loop
    if _voice_thread is not None and _voice_thread.is_alive():
        print('[deep-voice] já está rodando')
        return
    _voice_thread = threading.Thread(target=_run_voice, daemon=True,
                                     name='deep-voice')
    _voice_thread.start()


def disable_deep_voice():
    global _voice_loop
    if _voice_loop is not None:
        try:
            _voice_loop.stop()          # fecha o microfone e encerra o loop
        except Exception:
            pass


def _run_voice():
    global _voice_loop
    try:
        print('[deep-voice] carregando whisper + Fish Audio...')
        _voice_loop = _load_loop()
        print(f"[deep-voice] ativo! voz={g.voice_reference_id} "
              f"mic={g.voice_input_device} out={g.voice_output_device} "
              f"monitor={getattr(g, 'voice_monitor_device', None)}")
        _voice_loop.run(language=g.voice_language)
    except Exception as e:
        print(f'[deep-voice] parou: {e}')
