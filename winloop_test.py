# Grava por 6s direto do CABLE Output #1 enquanto pedimos pro usuário falar
import sys, time, wave
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, sounddevice as sd

sr = int(sd.query_devices(1)['default_samplerate'])
print(f"Gravando 7s do CABLE Output (#1) @ {sr}Hz...")
print(">>> FALE AGORA via DEEP VOICE / Testar voz! <<<")
rec = sd.rec(int(7*sr), samplerate=sr, channels=1, device=1)
sd.wait()
arr = rec[:,0]
rms = float(np.sqrt(np.mean(arr**2)))
peak = float(np.max(np.abs(arr)))
print(f"RMS total: {rms:.4f} | pico: {peak:.3f}")
# salva pra analizar silêncio no meio (se TTS toca e para)
with wave.open("diag_cable.wav","wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((np.clip(arr,-1,1)*32767).astype(np.int16).tobytes())
print("salvo em diag_cable.wav")
win = int(0.5*sr)
for s in range(0, len(arr)-win, win):
    seg = arr[s:s+win]
    r = float(np.sqrt(np.mean(seg**2)))
    print(f"  {s/sr:4.1f}s RMS {r:.3f}")
