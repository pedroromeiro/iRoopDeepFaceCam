import os
import webbrowser
import customtkinter as ctk
from typing import Callable, Tuple,  List
import cv2
from PIL import Image, ImageOps
from cv2_enumerate_cameras import enumerate_cameras  # Add this import
import modules.globals
import modules.metadata
from modules.face_analyser import get_one_face, get_one_face_left, get_one_face_right,get_many_faces
from modules.capturer import get_video_frame, get_video_frame_total
from modules.processors.frame.core import get_frame_processors_modules


from modules.utilities import is_image, is_video, resolve_relative_path, has_image_extension
import numpy as np
import time

global camera
camera = None

ROOT = None
ROOT_HEIGHT = 900
ROOT_WIDTH = 600

PREVIEW = None
PREVIEW_IMAGE = None
PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH  = 1200
PREVIEW_DEFAULT_WIDTH  = 640
PREVIEW_DEFAULT_HEIGHT = 360
BLUR_SIZE=1

RECENT_DIRECTORY_SOURCE = None
RECENT_DIRECTORY_TARGET = None
RECENT_DIRECTORY_OUTPUT = None

preview_label = None
preview_label_cam = None
preview_slider = None
source_label = None
target_label = None
status_label = None

img_ft, vid_ft = modules.globals.file_types


def init(start: Callable[[], None], destroy: Callable[[], None]) -> ctk.CTk:
    global ROOT, PREVIEW, PREVIEW_IMAGE

    ROOT = create_root(start, destroy)
    PREVIEW = create_preview(ROOT)
    PREVIEW_IMAGE = create_preview_image(ROOT)

    return ROOT

def create_root(start: Callable[[], None], destroy: Callable[[], None]) -> ctk.CTk:
    
    global source_label, target_label, status_label
    global preview_size_var, mouth_mask_var,mask_size_var
    global mask_down_size_var,mask_feather_ratio_var
    global flip_faces_value,fps_label,stickyface_var
    global detect_face_right_value,filter_var
    global pseudo_threshold_var,both_faces_var
    global face_tracking_value,many_faces_var,pseudo_face_var,rot_range_var,face_index_var
    global target_face1_value,target_face2_value,target_face3_value,target_face4_value,target_face5_value
    global target_face6_value,target_face7_value,target_face8_value,target_face9_value,target_face10_value
    global pseudo_face_switch, stickiness_dropdown, pseudo_threshold_dropdown, clear_tracking_button
    global embedding_weight_size_var,position_size_var,old_embedding_size_var,new_embedding_size_var
    global weight_distribution_size_var,embedding_weight_size_dropdown,weight_distribution_size_dropdown
    global position_size_dropdown, old_embedding_size_dropdown,new_embedding_size_dropdown,camera_var

    ctk.deactivate_automatic_dpi_awareness()
    ctk.set_appearance_mode('system')
    ctk.set_default_color_theme(resolve_relative_path('ui.json'))

    root = ctk.CTk()
    root.minsize(ROOT_WIDTH, ROOT_HEIGHT)
    root.title(f'{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}')
    root.configure()
    root.protocol('WM_DELETE_WINDOW', lambda: destroy())

    modules.globals.face_index_var = ctk.StringVar(value="0")
    y_start = 0.01
    y_increment = 0.05

    info_label = ctk.CTkLabel(root, text='Webcam takes 30 seconds to start on first face detection', justify='center')
    info_label.place(relx=0, rely=0, relwidth=1)
    fps_label = ctk.CTkLabel(root, text='FPS:  ', justify='center',font=("Arial", 12))
    fps_label.place(relx=0, rely=0.04, relwidth=1)
    
    # Image preview area
    source_label = ctk.CTkLabel(root, text=None)
    source_label.place(relx=0.03, rely=y_start + 0.40*y_increment, relwidth=0.40, relheight=0.15)

    target_label = ctk.CTkLabel(root, text=None)
    target_label.place(relx=0.58, rely=y_start + 0.40*y_increment, relwidth=0.40, relheight=0.15)

    y_align = 3.35

    # Buttons for selecting source and target
    select_face_button = ctk.CTkButton(root, text='Select a face/s\n(left to right 10 faces max)', cursor='hand2', command=lambda: select_source_path())
    select_face_button.place(relx=0.05, rely=y_start + 3.35*y_increment, relwidth=0.36, relheight=0.06)

    # Initialize and create rotation range dropdown
    filter_var = ctk.StringVar(value="Normal")
    filter_dropdown = ctk.CTkOptionMenu(root, values=["Normal", "White Ink", "Black Ink", "Pencil"],
                                        variable=filter_var,
                                        font=("Arial", 12),
                                        command=fliter)
    filter_dropdown.place(relx=0.42, rely=y_start + 3.35*y_increment, relwidth=0.17)


    select_target_button = ctk.CTkButton(root, text='Select a target\n( Image / Video )', cursor='hand2', command=lambda: select_target_path())
    select_target_button.place(relx=0.60, rely=y_start + 3.35*y_increment, relwidth=0.36, relheight=0.06)


    ##### Face Rotation range Frame

    # Outline frame for face rotation range and dropdown
    face_rot_frame = ctk.CTkFrame(root, fg_color="transparent", border_width=1, border_color="grey")
    face_rot_frame.place(relx=0.02, rely=y_start + 5.0*y_increment, relwidth=0.96, relheight=0.05)

    # Create shared StringVar in modules.globals
    if not hasattr(modules.globals, 'face_rot_range'):
        modules.globals.face_rot_range = ctk.StringVar(value="0")

    # Function to handle rotation range changes
    def update_rotation_range(size):
        modules.globals.face_rot_range= int(size)
        modules.globals.rot_range_dropdown_preview.set(size)

    # Create rotation range label
    face_rot_label = ctk.CTkLabel(face_rot_frame, text="Face Rotation Range in Video (+90) (?) (-90) ->", font=("Arial", 16))
    face_rot_label.place(relx=0.02, rely=0.5, relheight=0.5, anchor="w")

    # Initialize and create rotation range dropdown
    modules.globals.rot_range_var = ctk.StringVar(value="0")
    rot_range_dropdown = ctk.CTkOptionMenu(face_rot_frame, values=["0", "90", "180", "-90"],
                                        variable=modules.globals.rot_range_var,
                                        command=update_rotation_range)
    rot_range_dropdown.place(relx=0.98, rely=0.5, relwidth=0.2, anchor="e")

    # Store the switch in modules.globals for access from create_preview
    modules.globals.rot_range_dropdown_preview = rot_range_dropdown


    # Left column of switches
    both_faces_var = ctk.BooleanVar(value=modules.globals.both_faces)
    both_faces_switch = ctk.CTkSwitch(root, text='Use First Two Source Faces', variable=both_faces_var, cursor='hand2',
                                    command=lambda: both_faces(modules.globals, 'both_faces', both_faces_var.get()))
    both_faces_switch.place(relx=0.03, rely=y_start + 6.4*y_increment, relwidth=0.8)

    flip_faces_value = ctk.BooleanVar(value=modules.globals.flip_faces)
    flip_faces_switch = ctk.CTkSwitch(root, text='Flip First Two Source Faces', variable=flip_faces_value, cursor='hand2',
                                    command=lambda: flip_faces('flip_faces', flip_faces_value.get()))
    flip_faces_switch.place(relx=0.03, rely=y_start + 7.1*y_increment, relwidth=0.8)

    detect_face_right_value = ctk.BooleanVar(value=modules.globals.detect_face_right)
    detect_face_right_switch = ctk.CTkSwitch(root, text='Detect Target Faces From Right', variable=detect_face_right_value, cursor='hand2',
                                    command=lambda: detect_faces_right('detect_face_right', detect_face_right_value.get()))
    detect_face_right_switch.place(relx=0.03, rely=y_start + 7.8*y_increment, relwidth=0.8)

    many_faces_var = ctk.BooleanVar(value=modules.globals.many_faces)
    many_faces_switch = ctk.CTkSwitch(root, text='Use All Source Faces (10 Max)', variable=many_faces_var, cursor='hand2',
                                    command=lambda: many_faces('many_faces', many_faces_var.get()))
    many_faces_switch.place(relx=0.03, rely=y_start + 8.5*y_increment, relwidth=0.8)

    show_target_face_box_var = ctk.BooleanVar(value=modules.globals.show_target_face_box)
    show_target_face_box_switch = ctk.CTkSwitch(root, text='Show InsightFace Landmarks', variable=show_target_face_box_var, cursor='hand2',
                                    command=lambda: setattr(modules.globals, 'show_target_face_box', show_target_face_box_var.get()))
    show_target_face_box_switch.place(relx=0.03, rely=y_start + 9.2*y_increment, relwidth=0.8)

    show_mouth_mask_var = ctk.BooleanVar(value=modules.globals.show_mouth_mask_box)
    show_mouth_mask_switch = ctk.CTkSwitch(root, text='Show Mouth Mask Box', variable=show_mouth_mask_var, cursor='hand2',
                                    command=lambda: setattr(modules.globals, 'show_mouth_mask_box', show_mouth_mask_var.get()))
    show_mouth_mask_switch.place(relx=0.03, rely=y_start + 9.9*y_increment, relwidth=0.8)

    # --- DEEP VOICE: switch para ativar o clone de voz junto com a facecam ---
    from modules import voice_bridge

    def toggle_deep_voice():
        if deep_voice_var.get():
            modules.globals.voice_clone_enabled = True
            voice_bridge.enable_deep_voice()
        else:
            modules.globals.voice_clone_enabled = False
            print('[deep-voice] desligado (Ctrl+C na janela encerra por completo)')
        # sincroniza o switch da janela LIVE, se ela existir
        if hasattr(modules.globals, 'deep_voice_switch_preview'):
            sw = modules.globals.deep_voice_switch_preview
            sw.select() if deep_voice_var.get() else sw.deselect()

    deep_voice_name = (modules.globals.voice_reference_id or '')[:12] or 'padrão'
    deep_voice_var = ctk.BooleanVar(value=modules.globals.voice_clone_enabled)
    deep_voice_switch = ctk.CTkSwitch(root,
                                      text='DEEP VOICE',
                                      variable=deep_voice_var, cursor='hand2',
                                      command=toggle_deep_voice)
    deep_voice_switch.place(relx=0.03, rely=y_start + 10.5*y_increment, relwidth=0.24)

    # --- Campo editável: ID da voz clonada (Fish Audio) ---
    def apply_voice_id(event=None):
        vid = voice_id_entry.get().strip()
        if len(vid) < 8:
            try:
                status_label.configure(text='ID de voz inválido (muito curto)')
            except Exception:
                pass
            return
        voice_bridge.set_voice_reference(vid)
        try:
            status_label.configure(text=f'Voz atualizada: {vid[:10]}...')
        except Exception:
            pass

    voice_id_entry = ctk.CTkEntry(root, font=('Arial', 10),
                                  placeholder_text='ID da voz (Fish)')
    voice_id_entry.place(relx=0.28, rely=y_start + 10.47*y_increment,
                         relwidth=0.18, relheight=0.034)
    try:
        voice_id_entry.insert(0, voice_bridge.load_voice_id() or '')
    except Exception:
        pass
    voice_id_entry.bind('<Return>', apply_voice_id)
    voice_id_entry.bind('<FocusOut>', apply_voice_id)

    def test_deep_voice():
        """Botão TESTAR: toca uma frase de amostra com a voz escolhida."""
        import threading
        global status_label
        try:
            cur = (modules.globals.voice_reference_id or '')[:10]
            status_label.configure(text=f'Testando voz {cur}... aguarde')
        except Exception:
            pass
        def _say():
            from voice_fish import fish_tts, get_api_key, play_bytes
            import sounddevice as sd
            try:
                key = get_api_key(None)
                data = fish_tts('Olá! Esta é a minha nova voz, em português do Brasil!',
                                key, 's2.1-pro-free',
                                modules.globals.voice_reference_id)
                # sai no mesmo device configurado pro deep voice
                out = modules.globals.voice_output_device
                if out is None:
                    out = sd.default.device[1]
                play_bytes(data, out, 44100)
                msg = 'Teste de voz concluído ✓'
            except Exception as e:
                msg = f'Erro no teste de voz: {e}'
            print(f'[deep-voice] {msg}')
            try:
                status_label.configure(text=msg)
            except Exception:
                pass
        threading.Thread(target=_say, daemon=True).start()

    # --- Botão REPETIR: captura UMA frase sua e devolve na voz clonada ---
    def repeat_my_phrase():
        """Fale algo; o app escuta essa única frase e responde na voz clonada.

        Funciona como um push-to-talk de mão única: sem o modo live ligado,
        é a forma mais rápida de validar troca de voz/precisão.
        """
        import threading
        global status_label

        def _one_shot():
            import numpy as np
            import sounddevice as sd
            from faster_whisper import WhisperModel
            from voice_fish import (fish_tts_stream_pcm, play_pcm_stream,
                                     get_api_key)
            try:
                mic = voice_bridge.get_input_device()
                out = voice_bridge.get_output_device()
                vid = modules.globals.voice_reference_id
                key = get_api_key(None)

                status_msg_1 = 'REPETINDO: fale agora! (uma frase só)'
                try: status_label.configure(text=status_msg_1)
                except Exception: pass
                print('[repetir]', status_msg_1)

                # grava até 8s ou silêncio de 0.9s (frontdoor VAD simples)
                sr = 16000
                chunks, triggered, silent_for, total = [], False, 0.0, 0.0
                import queue as _q
                audio_q = _q.Queue()

                def cb(indata, frames, t, status):
                    mono = indata[:, 0]
                    audio_q.put((mono.copy(), float(np.sqrt(np.mean(mono**2)))))

                import time as _time
                with sd.InputStream(device=mic, channels=1, samplerate=sr,
                                    blocksize=int(0.05*sr), callback=cb):
                    t_end = _time.time() + 9
                    while _time.time() < t_end and total < 7.5:
                        try:
                            mono, rms = audio_q.get(timeout=0.1)
                        except _q.Empty:
                            continue
                        db = 20 * np.log10(rms + 1e-9)
                        dt = len(mono) / sr
                        total += dt
                        if db >= -40:
                            chunks.append(mono); triggered = True; silent_for = 0.0
                        elif triggered:
                            chunks.append(mono); silent_for += dt
                            if silent_for > 0.9:
                                break
                if not chunks:
                    msg = 'REPETIR: não ouvi nada. Tenta de novo?'
                    print('[repetir]', msg); status_label.configure(text=msg); return
                speech = np.concatenate(chunks)[:int(total*sr)]
                # corta silêncio final
                if silent_for > 0:
                    speech = speech[:max(1, int(len(speech) - silent_for*sr))]

                stt_t0 = _time.time()
                whisper = WhisperModel('large-v3', device='cuda',
                                       compute_type='int8_float16')
                segs, info = whisper.transcribe(speech.astype(np.float32),
                    language='pt', condition_on_previous_text=False,
                    vad_filter=dict(min_silence_duration_ms=250, speech_pad_ms=120),
                    beam_size=5, best_of=3, temperature=0.0,
                    no_speech_threshold=0.6, word_timestamps=False)
                text = " ".join(s.text.strip() for s in segs).strip()
                if not text:
                    msg = 'REPETIR: não entendi a frase.'
                    print('[repetir]', msg); status_label.configure(text=msg); return
                print(f'[repetir] Você disse ({_time.time()-stt_t0:.2f}s): {text}')
                status_label.configure(text=f'Você disse: {text}')

                pcm = fish_tts_stream_pcm(text, key, 's2.1-pro-free', vid,
                                          sample_rate=44100, language='pt')
                play_pcm_stream(pcm, out, 44100,
                                monitor_device=getattr(modules.globals,
                                                       'voice_monitor_device', None))
                print('[repetir] ✔ respondido na voz clonada')
                status_label.configure(text='✔ ' + text[:80])
            except Exception as e:
                print(f'[repetir] erro: {e}')
                try: status_label.configure(text=f'REPETIR erro: {e}')
                except Exception: pass
        threading.Thread(target=_one_shot, daemon=True).start()

    # (botão "Testar" fica dentro da janela de vozes — libera espaço na linha)

    # --- Botão VOZ: lista suas vozes clonadas e troca ao vivo ---
    def open_voice_picker():
        from voice_fish import list_my_voices
        win = ctk.CTkToplevel(root)
        win.title('Vozes clonadas (Fish Audio)')
        win.geometry('680x250')
        win.attributes('-topmost', True)
        info = ctk.CTkLabel(win, text='Carregando suas vozes...', font=('Arial', 12))
        info.pack(pady=(12, 6))
        try:
            voices = list_my_voices()
        except Exception as e:
            info.configure(text=f'Erro ao buscar vozes: {e}')
            return
        if not voices:
            info.configure(text='Nenhuma voz encontrada na sua conta.')
            return
        voices.sort(key=lambda t: (t[0] or '').lower())
        labels = [f'{i+1:02d}. {t}' for i, (t, vid) in enumerate(voices)]
        idmap = {lbl: vid for lbl, (t, vid) in zip(labels, voices)}
        cur = modules.globals.voice_reference_id
        var = ctk.StringVar(value=labels[0])
        for lbl, vid in idmap.items():
            if vid == cur:
                var.set(lbl)
                break
        info.configure(text='Selecione a voz — aplica na hora, sem reiniciar:')

        def choose(choice):
            vid = idmap.get(choice)
            if not vid:
                return
            voice_bridge.set_voice_reference(vid)
            try:
                voice_id_entry.delete(0, 'end')
                voice_id_entry.insert(0, vid)
                status_label.configure(text=f'Voz: {choice}')
            except Exception:
                pass
            win.destroy()

        opt = ctk.CTkOptionMenu(win, values=labels, variable=var,
                                command=choose, width=640, font=('Arial', 11))
        opt.pack(pady=6)

        def test_current():
            test_deep_voice()

        btn_row = ctk.CTkFrame(win, fg_color='transparent')
        btn_row.pack(pady=10)
        ctk.CTkButton(btn_row, text='Testar voz', command=test_current,
                      fg_color='#1f6feb', hover_color='#1857c7').pack(side='left', padx=8)
        ctk.CTkButton(btn_row, text='Fechar', command=win.destroy).pack(side='left', padx=8)

    voice_pick_button = ctk.CTkButton(root, text='Voz', cursor='hand2',
                                      command=open_voice_picker, fg_color='#7a3b9e',
                                      hover_color='#5f2d7d', font=('Arial', 9))
    voice_pick_button.place(relx=0.44, rely=y_start + 10.47*y_increment,
                            relwidth=0.075, relheight=0.034)

    # Botão REPETIR: ouve uma frase sua e devolve na voz clonada (push-to-talk)
    repeat_button = ctk.CTkButton(root, text='🔁', cursor='hand2',
                                  command=repeat_my_phrase, fg_color='#c23a22',
                                  hover_color='#9e2f1b', font=('Arial', 13),
                                  width=28, height=24)
    repeat_button.place(relx=0.520, rely=y_start + 10.51*y_increment,
                        relwidth=0.035, relheight=0.030)

    # --- Botão MIC: escolher microfone do deep voice ---
    def open_mic_picker():
        import sounddevice as sd
        win = ctk.CTkToplevel(root)
        win.title('Microfone do Deep Voice')
        win.geometry('640x150')
        win.attributes('-topmost', True)
        try:
            devs = sd.query_devices()
        except Exception as e:
            ctk.CTkLabel(win, text=f'Erro ao listar dispositivos: {e}').pack(pady=20)
            return
        seen, items = set(), []
        for i, d in enumerate(devs):
            nm = d['name']
            if d['max_input_channels'] <= 0 or 'Mapeador' in nm or 'Driver' in nm:
                continue
            key = nm.split('(')[0].strip()
            if key in seen:
                continue
            seen.add(key)
            items.append((i, nm))
        if not items:
            ctk.CTkLabel(win, text='Nenhum microfone encontrado').pack(pady=20)
            return
        labels = [f'{nm}  [{i}]' for i, nm in items]
        cur = voice_bridge.get_input_device()
        current_label = next((l for (i, nm), l in zip(items, labels) if i == cur), labels[0])
        var = ctk.StringVar(value=current_label)
        ctk.CTkLabel(win, text='Escolha o microfone que o deep voice vai escutar:',
                     font=('Arial', 13)).pack(pady=(14, 6))
        def choose(choice):
            try:
                idx = int(choice.rsplit('[', 1)[1].rstrip(']'))
            except Exception:
                return
            voice_bridge.set_input_device(idx)
            try:
                status_label.configure(text=f'Mic deep voice: {choice.rsplit("  [", 1)[0]}')
            except Exception:
                pass
            win.destroy()
        opt = ctk.CTkOptionMenu(win, values=labels, variable=var,
                                command=choose, width=600, font=('Arial', 11))
        opt.pack(pady=4)
        ctk.CTkButton(win, text='Fechar', command=win.destroy).pack(pady=8)

    mic_button = ctk.CTkButton(root, text='Mic', cursor='hand2',
                               command=open_mic_picker, fg_color='#8a5a00',
                               hover_color='#6e4700', font=('Arial', 9))
    mic_button.place(relx=0.56, rely=y_start + 10.47*y_increment,
                     relwidth=0.075, relheight=0.034)

    # --- Botão OUT: escolher a saída de voz (fones, Voicemeeter/Discord...) ---
    def open_out_picker():
        import sounddevice as sd
        win = ctk.CTkToplevel(root)
        win.title('Saída do Deep Voice')
        win.geometry('640x150')
        win.attributes('-topmost', True)
        try:
            devs = sd.query_devices()
        except Exception as e:
            ctk.CTkLabel(win, text=f'Erro ao listar dispositivos: {e}').pack(pady=20)
            return
        seen, items = set(), []
        for i, d in enumerate(devs):
            nm = d['name']
            if d['max_output_channels'] <= 0:
                continue
            # exclui entradas virtuais do Voicemeeter (são "Inputs", não saídas úteis)
            if 'Voicemeeter' in nm and 'Input' not in nm:
                continue
            key = nm.split('(')[0].strip()
            if key in seen:
                continue
            seen.add(key)
            items.append((i, nm))
        if not items:
            ctk.CTkLabel(win, text='Nenhuma saída encontrada').pack(pady=20)
            return
        labels = [f'{nm}  [{i}]' for i, nm in items]
        cur = voice_bridge.get_output_device()
        current_label = next((l for (i, nm), l in zip(items, labels) if i == cur), labels[0])
        var = ctk.StringVar(value=current_label)
        ctk.CTkLabel(win, text='Para onde a voz clonada deve sair? '
                               '(Voicemeeter Input = Discord/mic virtual)',
                     font=('Arial', 13)).pack(pady=(14, 6))
        def choose(choice):
            try:
                idx = int(choice.rsplit('[', 1)[1].rstrip(']'))
            except Exception:
                return
            voice_bridge.set_output_device(idx)
            try:
                status_label.configure(text=f'Saída de voz: {choice.rsplit("  [", 1)[0]}')
            except Exception:
                pass
            win.destroy()
        opt = ctk.CTkOptionMenu(win, values=labels, variable=var,
                                command=choose, width=600, font=('Arial', 11))
        opt.pack(pady=4)
        ctk.CTkButton(win, text='Fechar', command=win.destroy).pack(pady=8)

    out_button = ctk.CTkButton(root, text='Out', cursor='hand2',
                               command=open_out_picker, fg_color='#0b6e4f',
                               hover_color='#095a40', font=('Arial', 9))
    out_button.place(relx=0.64, rely=y_start + 10.47*y_increment,
                     relwidth=0.075, relheight=0.034)

    # --- TRADUÇÃO AO VIVO (pt-BR -> EN/ES) via Gemini ---
    def set_translate_choice(choice):
        target = {'Tradução: OFF': '', 'Tradução: EN': 'en',
                  'Tradução: ES': 'es'}.get(choice, '')
        voice_bridge.set_translation_target(target)
        try:
            status_label.configure(
                text='Tradução ao vivo: ' + (('pt -> ' + target.upper()) if target else 'desligada'))
        except Exception:
            pass

    current_target = getattr(modules.globals, 'voice_translate_to', '') or ''
    translate_var = ctk.StringVar(value={'en': 'Tradução: EN', 'es': 'Tradução: ES'}.get(current_target, 'Tradução: OFF'))
    translate_dropdown = ctk.CTkOptionMenu(
        root, values=['Tradução: OFF', 'Tradução: EN', 'Tradução: ES'],
        variable=translate_var, command=set_translate_choice,
        fg_color='#5a2d82', button_color='#452063',
        button_hover_color='#6b3a99', font=('Arial', 10))
    translate_dropdown.place(relx=0.72, rely=y_start + 10.49*y_increment,
                             relwidth=0.26, relheight=0.034)

    # Create a shared BooleanVar in modules.globals
    if not hasattr(modules.globals, 'flipX_var'):
        modules.globals.flipX_var = ctk.BooleanVar(value=modules.globals.flip_x)

    # Right column of switches
    def toggle_flipX():
        is_flipX = modules.globals.flipX_var.get()
        modules.globals.flip_x = is_flipX
        if hasattr(modules.globals, 'flipX_switch_preview'):
            modules.globals.flipX_switch_preview.select() if is_flipX else modules.globals.flipX_switch_preview.deselect()

    live_flip_x_var = ctk.BooleanVar(value=modules.globals.flip_x)


    live_flip_x_vswitch = ctk.CTkSwitch(root, text='Flip X',variable=modules.globals.flipX_var, cursor='hand2',
                                      command=toggle_flipX)
    live_flip_x_vswitch.place(relx=0.55, rely=y_start + 6.4*y_increment, relwidth=0.2)


    # Store the switch in modules.globals for access from create_root
    modules.globals.flipX_switch_preview = live_flip_x_vswitch

   # Create a shared BooleanVar in modules.globals
    if not hasattr(modules.globals, 'flipY_var'):
        modules.globals.flipY_var = ctk.BooleanVar(value=modules.globals.flip_y)

    # Right column of switches
    def toggle_flipY():
        is_flipY = modules.globals.flipY_var.get()
        modules.globals.flip_y = is_flipY
        if hasattr(modules.globals, 'flipX_switch_preview'):
            modules.globals.flipY_switch_preview.select() if is_flipY else modules.globals.flipY_switch_preview.deselect()


    live_flip_y_var = ctk.BooleanVar(value=modules.globals.flip_y)
    live_flip_y_switch = ctk.CTkSwitch(root, text='Flip Y',variable=modules.globals.flipY_var, cursor='hand2',
                                      command=toggle_flipY)
    live_flip_y_switch.place(relx=0.80, rely=y_start + 6.4*y_increment, relwidth=0.2)

    # Store the switch in modules.globals for access from create_root
    modules.globals.flipY_switch_preview = live_flip_y_switch

    keep_fps_var = ctk.BooleanVar(value=modules.globals.keep_fps)
    keep_fps_switch = ctk.CTkSwitch(root, text='Keep fps', variable=keep_fps_var, cursor='hand2',
                                    command=lambda: setattr(modules.globals, 'keep_fps', keep_fps_var.get()))
    keep_fps_switch.place(relx=0.55, rely=y_start + 7.1*y_increment, relwidth=0.4)

    keep_audio_var = ctk.BooleanVar(value=modules.globals.keep_audio)
    keep_audio_switch = ctk.CTkSwitch(root, text='Keep Audio', variable=keep_audio_var, cursor='hand2',
                                    command=lambda: setattr(modules.globals, 'keep_audio', keep_audio_var.get()))
    keep_audio_switch.place(relx=0.55, rely=y_start + 7.8*y_increment, relwidth=0.4)

    keep_frames_var = ctk.BooleanVar(value=modules.globals.keep_frames)
    keep_frames_switch = ctk.CTkSwitch(root, text='Keep Frames', variable=keep_frames_var, cursor='hand2',
                                    command=lambda: setattr(modules.globals, 'keep_frames', keep_frames_var.get()))
    keep_frames_switch.place(relx=0.55, rely=y_start + 8.5*y_increment, relwidth=0.4)

    nsfw_filter_var = ctk.BooleanVar(value=modules.globals.nsfw_filter)
    nsfw_filter_switch = ctk.CTkSwitch(root, text='NSFW Filter', variable=nsfw_filter_var, cursor='hand2',
                                    command=lambda: setattr(modules.globals, 'nsfw_filter', nsfw_filter_var.get()))
    nsfw_filter_switch.place(relx=0.55, rely=y_start + 9.2*y_increment, relwidth=0.4)

    enhancer_value = ctk.BooleanVar(value=modules.globals.fp_ui['face_enhancer'])
    enhancer_switch = ctk.CTkSwitch(root, text='Face Enhancer', variable=enhancer_value, cursor='hand2',
                                    command=lambda: update_tumbler('face_enhancer', enhancer_value.get()))
    enhancer_switch.place(relx=0.55, rely=y_start + 9.9*y_increment, relwidth=0.4)


    ##### Mouth Mask Frame

    # Outline frame for mouth mask and dropdown
    outline_frame = ctk.CTkFrame(root, fg_color="transparent", border_width=1, border_color="grey")
    outline_frame.place(relx=0.02, rely=y_start + 11.25*y_increment, relwidth=0.96, relheight=0.04)

   # Create a shared BooleanVar in modules.globals
    if not hasattr(modules.globals, 'mouth_mask_var'):
        modules.globals.mouth_mask_var = ctk.BooleanVar(value=modules.globals.mouth_mask)

    # Mouth mask switch
    def toggle_mouthmask():
        is_mouthmask = modules.globals.mouth_mask_var.get()
        modules.globals.mouth_mask = is_mouthmask
        if hasattr(modules.globals, 'mouth_mask_switch_preview'):
            modules.globals.mouth_mask_switch_preview.select() if is_mouthmask else modules.globals.mouth_mask_switch_preview.deselect()

    mouth_mask_switch = ctk.CTkSwitch(outline_frame, text='Mouth Mask | Feather, Padding, Top ->', 
                                      variable=modules.globals.mouth_mask_var, cursor='hand2',
                                      command=toggle_mouthmask)
    mouth_mask_switch.place(relx=0.02, rely=0.5, relwidth=0.6, relheight=0.9, anchor="w")

    # Store the switch in modules.globals for access from create_preview
    modules.globals.mouth_mask_switch_preview = mouth_mask_switch
    
    # Size dropdown (rightmost)
    mask_size_var = ctk.StringVar(value="1")
    mask_size_dropdown = ctk.CTkOptionMenu(outline_frame, values=["1","2","3","4","5","6","7","8","9","10","11","12","13","14","15","16","17","18","19","20","25","30","35","40","45","50"],
                                            variable=mask_size_var,
                                            command=mask_size)
    mask_size_dropdown.place(relx=0.98, rely=0.5, relwidth=0.1, anchor="e")

    # Down size dropdown
    mask_down_size_var = ctk.StringVar(value="0.50")
    mask_down_size_dropdown = ctk.CTkOptionMenu(outline_frame, values=["0.01","0.02","0.03","0.04","0.05","0.06","0.07","0.08","0.09","0.10","0.15","0.20","0.25","0.30","0.35","0.40","0.45","0.50","0.55","0.60","0.65","0.70","0.75","0.80","0.85","0.90","0.95","1.00","1.25","1.50","1.75","2.00","2.25","2.50","2.75","3.00"],
                                            variable=mask_down_size_var,
                                            command=mask_down_size)
    mask_down_size_dropdown.place(relx=0.87, rely=0.5, relwidth=0.12, anchor="e")

    # Feather ratio dropdown
    mask_feather_ratio_var = ctk.StringVar(value="8")
    mask_feather_ratio_size_dropdown = ctk.CTkOptionMenu(outline_frame, values=["1","2","3","4","5","6","7","8","9","10"],
                                            variable=mask_feather_ratio_var,
                                            command=mask_feather_ratio_size)
    mask_feather_ratio_size_dropdown.place(relx=0.76, rely=0.5, relwidth=0.1,  anchor="e")


    ##### Face Tracking Frame

    # Outline frame for face tracking
    outline_face_track_frame = ctk.CTkFrame(root, fg_color="transparent", border_width=1, border_color="grey")
    outline_face_track_frame.place(relx=0.02, rely=y_start + 12.15*y_increment, relwidth=0.96, relheight=0.23)
    # outline_face_track_frame.place(relx=0.02, rely=y_start + 11.9*y_increment, relwidth=0.96, relheight=0.24)
     # Face Tracking switch
    face_tracking_value = ctk.BooleanVar(value=modules.globals.face_tracking)
    face_tracking_switch = ctk.CTkSwitch(outline_face_track_frame, text='Auto Face Track', variable=face_tracking_value, cursor='hand2',
                                    command=lambda: face_tracking('face_tracking', face_tracking_value.get()))
    face_tracking_switch.place(relx=0.02, rely=0.1, relwidth=0.4)

    # Pseudo Face switch
    pseudo_face_var = ctk.BooleanVar(value=modules.globals.use_pseudo_face)
    pseudo_face_switch = ctk.CTkSwitch(outline_face_track_frame, text='Pseudo Face\n(fake face\nfor occlusions)', variable=pseudo_face_var, cursor='hand2',
                                    command=lambda: setattr(modules.globals, 'use_pseudo_face', pseudo_face_var.get()))
    pseudo_face_switch.place(relx=0.02, rely=0.3, relwidth=0.4)


    # Red box frame
    red_box_frame = ctk.CTkFrame(outline_face_track_frame, fg_color="transparent", border_width=1, border_color="#800000")
    red_box_frame.place(relx=0.32, rely=0.02, relwidth=0.31, relheight=0.65)

   
    tempFontSiz=10
    # Face Cosine Similarity label
    similarity_label = ctk.CTkLabel(red_box_frame, text="Similarity * Position",font=("Arial", 14) )
    similarity_label.place(relx=0.05, rely=0.01, relwidth=0.85 )
    # Target Face 1 label and value
    target_face1_label = ctk.CTkLabel(red_box_frame, text="Face 1:", font=("Arial", tempFontSiz))
    target_face1_label.place(relx=0.02, rely=0.18, relwidth=0.3)

    target_face1_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face1_value.place(relx=0.30, rely=0.18, relwidth=0.2)
    # Target Face 2 label and value
    target_face2_label = ctk.CTkLabel(red_box_frame, text="Face 2:", font=("Arial", tempFontSiz))
    target_face2_label.place(relx=0.02, rely=0.30, relwidth=0.3)

    target_face2_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face2_value.place(relx=0.30, rely=0.30, relwidth=0.2)

    target_face3_label = ctk.CTkLabel(red_box_frame, text="Face 3:", font=("Arial", tempFontSiz))
    target_face3_label.place(relx=0.02, rely=0.42, relwidth=0.3)

    target_face3_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face3_value.place(relx=0.30, rely=0.42, relwidth=0.2)

    target_face4_label = ctk.CTkLabel(red_box_frame, text="Face 4:", font=("Arial", tempFontSiz))
    target_face4_label.place(relx=0.02, rely=0.54, relwidth=0.3)

    target_face4_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face4_value.place(relx=0.30, rely=0.54, relwidth=0.2)

    target_face5_label = ctk.CTkLabel(red_box_frame, text="Face 5:", font=("Arial", tempFontSiz))
    target_face5_label.place(relx=0.02, rely=0.66, relwidth=0.3)

    target_face5_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face5_value.place(relx=0.30, rely=0.66, relwidth=0.2)



    target_face6_label = ctk.CTkLabel(red_box_frame, text="Face 6:", font=("Arial", tempFontSiz))
    target_face6_label.place(relx=0.50, rely=0.18, relwidth=0.3)

    target_face6_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face6_value.place(relx=0.78, rely=0.18, relwidth=0.2)

    target_face7_label = ctk.CTkLabel(red_box_frame, text="Face 7:", font=("Arial", tempFontSiz))
    target_face7_label.place(relx=0.50, rely=0.30, relwidth=0.3)

    target_face7_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face7_value.place(relx=0.78, rely=0.30, relwidth=0.2)

    target_face8_label = ctk.CTkLabel(red_box_frame, text="Face 8:", font=("Arial", tempFontSiz))
    target_face8_label.place(relx=0.50, rely=0.42, relwidth=0.3)

    target_face8_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face8_value.place(relx=0.78, rely=0.42, relwidth=0.2)

    target_face9_label = ctk.CTkLabel(red_box_frame, text="Face 9:", font=("Arial", tempFontSiz))
    target_face9_label.place(relx=0.50, rely=0.54, relwidth=0.3)

    target_face9_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face9_value.place(relx=0.78, rely=0.54, relwidth=0.2)

    target_face10_label = ctk.CTkLabel(red_box_frame, text="Face 10:", font=("Arial", tempFontSiz))
    target_face10_label.place(relx=0.52, rely=0.66, relwidth=0.3)

    target_face10_value = ctk.CTkLabel(red_box_frame, text="0.00", anchor="w", font=("Arial", tempFontSiz))
    target_face10_value.place(relx=0.78, rely=0.66, relwidth=0.2)
    #     # Target Face 2 label and value
    # target_face2_label = ctk.CTkLabel(red_box_frame, text="* MAX TWO FACE ON\nSCREEN DETECTED FROM\nLEFT OR RIGHT *", font=("Arial", 10))
    # target_face2_label.place(relx=0.05, rely=0.60, relwidth=0.9)


    # Stickiness Factor label
    stickiness_label = ctk.CTkLabel(outline_face_track_frame, text="Stickiness Factor",font=("Arial", 14))
    stickiness_label.place(relx=0.72, rely=0.01, relwidth=0.2)

    # Stickiness Greater label
    stickiness_greater_label = ctk.CTkLabel(outline_face_track_frame, text=">",font=("Arial", 14))
    stickiness_greater_label.place(relx=0.65, rely=0.14, relwidth=0.1)

    # Stickiness Factor dropdown
    stickyface_var = ctk.StringVar(value="0.20")
    stickiness_dropdown = ctk.CTkOptionMenu(outline_face_track_frame, values=["0.05","0.10","0.15","0.20","0.25","0.30","0.35","0.40","0.45","0.50","0.55","0.60","0.65","0.70","0.75","0.80","0.85","0.90","0.95","1.00"],
                                            variable=stickyface_var,
                                            command=stickiness_factor_size)
    stickiness_dropdown.place(relx=0.75, rely=0.14, relwidth=0.15)


    # Stickiness Greater label
    pseudo_threshold_greater_label = ctk.CTkLabel(outline_face_track_frame, text="<",font=("Arial", 14))
    pseudo_threshold_greater_label.place(relx=0.65, rely=0.30, relwidth=0.1)

    # Pseudo Threshold dropdown
    pseudo_threshold_var = ctk.StringVar(value="0.20")
    pseudo_threshold_dropdown = ctk.CTkOptionMenu(outline_face_track_frame, values=["0.05","0.10","0.15","0.20","0.25","0.30","0.35","0.40","0.45","0.50","0.55","0.60","0.65","0.70","0.75","0.80","0.85","0.90","0.95","1.00"],
                                                variable=pseudo_threshold_var,
                                                command=pseudo_threshold_size)
    pseudo_threshold_dropdown.place(relx=0.75, rely=0.30, relwidth=0.15)

    # Pseudo Threshold label
    pseudo_threshold_label = ctk.CTkLabel(outline_face_track_frame, text="Pseudo Threshold",font=("Arial", 14))
    pseudo_threshold_label.place(relx=0.72, rely=0.42, relwidth=0.2)


    # Clear Face Tracking Data button
    clear_tracking_button = ctk.CTkButton(outline_face_track_frame, text="Reset Face Tracking", 
                                        command=clear_face_tracking_data)
    clear_tracking_button.place(relx=0.65, rely=0.55, relwidth=0.34)

    track_settings_label = ctk.CTkLabel(outline_face_track_frame, text="Embedding Weight   *   Weight Distribution   +   Position Weight            Old Weight   +   New Weight", font=("Arial", 12))
    track_settings_label.place(relx=0.01, rely=0.68, relwidth=0.96)


    embedding_weight_size_var = ctk.StringVar(value="0.60")
    embedding_weight_size_dropdown = ctk.CTkOptionMenu(outline_face_track_frame, values=["0.05","0.10","0.15","0.20","0.25","0.30","0.35","0.40","0.45","0.50","0.55","0.60","0.65","0.70","0.75","0.80","0.85","0.90","0.95","1.00"],
                                            variable=embedding_weight_size_var,
                                            command=embedding_weight_size)
    embedding_weight_size_dropdown.place(relx=0.03, rely=0.84, relwidth=0.13)

    weight_distribution_size_var = ctk.StringVar(value="1.00")
    weight_distribution_size_dropdown = ctk.CTkOptionMenu(outline_face_track_frame, values=["0.05","0.15","0.25","0.35","0.45","0.55","0.65","0.75","0.85","0.95","1.00","1.25","1.50","1.75","2.00","2.25","2.50","2.75","3.00","3.25","3.50","3.75","4.00","4.25","4.50","4.75","5.00"],
                                            variable=weight_distribution_size_var,
                                            command=weight_wistribution_size)
    weight_distribution_size_dropdown.place(relx=0.25, rely=0.84, relwidth=0.13)

    # Down size dropdown
    position_size_var = ctk.StringVar(value="0.40")
    position_size_dropdown = ctk.CTkOptionMenu(outline_face_track_frame, values=["0.05","0.10","0.15","0.20","0.25","0.30","0.35","0.40","0.45","0.50","0.55","0.60","0.65","0.70","0.75","0.80","0.85","0.90","0.95","1.00"],
                                            variable=position_size_var,
                                            command=position_size)
    position_size_dropdown.place(relx=0.48, rely=0.84, relwidth=0.13)

    # Feather ratio dropdown
    old_embedding_size_var = ctk.StringVar(value="0.90")
    old_embedding_size_dropdown = ctk.CTkOptionMenu(outline_face_track_frame, values=["0.05","0.10","0.15","0.20","0.25","0.30","0.35","0.40","0.45","0.50","0.55","0.60","0.65","0.70","0.75","0.80","0.85","0.90","0.95","1.00"],
                                            variable=old_embedding_size_var,
                                            command=old_embedding_size)
    old_embedding_size_dropdown.place(relx=0.68, rely=0.84, relwidth=0.13)

    # Feather ratio dropdown
    new_embedding_size_var = ctk.StringVar(value="0.10")
    new_embedding_size_dropdown = ctk.CTkOptionMenu(outline_face_track_frame, values=["0.05","0.10","0.15","0.20","0.25","0.30","0.35","0.40","0.45","0.50","0.55","0.60","0.65","0.70","0.75","0.80","0.85","0.90","0.95","1.00"],
                                            variable=new_embedding_size_var,
                                            command=new_embedding_size)
    new_embedding_size_dropdown.place(relx=0.84, rely=0.84, relwidth=0.13)


    # Bottom buttons
    button_width = 0.18  # Width of each button
    button_height = 0.05  # Height of each button
    button_y = 0.85  # Y position of the buttons
    space_between = (1 - (button_width * 5)) / 6  # Space between buttons

    start_button = ctk.CTkButton(root, text='Start', cursor='hand2', command=lambda: select_output_path(start))
    start_button.place(relx=space_between, rely=button_y, relwidth=button_width, relheight=button_height)

    preview_button = ctk.CTkButton(root, text='Preview', cursor='hand2', command=lambda: toggle_preview())
    preview_button.place(relx=space_between*2 + button_width, rely=button_y, relwidth=button_width, relheight=button_height)

    donate_button = ctk.CTkButton(root, text='BuyMeACoffee', cursor='hand2', 
                                 command=lambda: webbrowser.open('https://buymeacoffee.com/ivideogameboss'),
                                 font=("Arial", 14))  # Added font parameter here
    donate_button.place(relx=space_between*3 + button_width*2, rely=button_y, relwidth=button_width, relheight=button_height)


    live_button = ctk.CTkButton(root, text='Live', cursor='hand2', command=lambda: webcam_preview(), fg_color="green", hover_color="dark green")
    live_button.place(relx=space_between*4 + button_width*3, rely=button_y, relwidth=button_width, relheight=button_height)

    preview_size_var = ctk.StringVar(value="640x360")
    preview_size_dropdown = ctk.CTkOptionMenu(root, values=["426x240","480x270","512x288","640x360","854x480", "960x540", "1280x720", "1920x1080"],
                                              variable=preview_size_var,
                                              command=update_preview_size,
                                              fg_color="green", button_color="dark green", button_hover_color="forest green")
    preview_size_dropdown.place(relx=space_between*5 + button_width*4, rely=button_y, relwidth=button_width, relheight=button_height)

    button_y = 0.91  # Y position of the buttons

    # --- Camera Selection ---
    camera_label = ctk.CTkLabel(root, text="Select Camera:")
    camera_label.place(relx=0.03, rely=button_y, relwidth=button_width+0.05)

    # Get available cameras
    try:
        available_cameras = enumerate_cameras()
        camera_names = [f"{cam.name} ({cam.index})" for cam in available_cameras]
        if not camera_names:
           
           initial_camera = "Select Default Camera"
           modules.globals.camera_index = 0
        else:
          # Set the initial camera if available
          initial_camera = camera_names[0]
        
    except Exception:
          camera_names = ["Select Default Camera"]
          initial_camera = "Select Default Camera"
          modules.globals.camera_index = 0
        
    camera_var = ctk.StringVar(value=initial_camera)
    camera_optionmenu = ctk.CTkOptionMenu(root, values=camera_names if camera_names else ["Select Default Camera"],
                                              variable=camera_var,
                                              command=select_camera,  # Corrected line: pass function directly
                                              fg_color="grey", button_color="dark grey", button_hover_color="light grey")
    camera_optionmenu.place(relx=0.25, rely=button_y, relwidth=0.70)

    #Store the camera_var and optionmenu in modules.globals
    modules.globals.camera_var = camera_var
    modules.globals.camera_optionmenu = camera_optionmenu

    # Select the first camera if available
    if initial_camera != "Select Default Camera":
      select_camera()

    
    # Status and donate labels
    status_label = ctk.CTkLabel(root, text=None, justify='center')
    status_label.place(relx=0.05, rely=0.95, relwidth=0.9)

    if not modules.globals.face_tracking:
        pseudo_face_switch.configure(state="disabled")
        stickiness_dropdown.configure(state="disabled")
        pseudo_threshold_dropdown.configure(state="disabled")
        clear_tracking_button.configure(state="disabled")
        embedding_weight_size_dropdown.configure(state="disabled")
        weight_distribution_size_dropdown.configure(state="disabled")
        position_size_dropdown.configure(state="disabled")
        old_embedding_size_dropdown.configure(state="disabled")
        new_embedding_size_dropdown.configure(state="disabled")

    return root

def select_camera(*args):
    
    camera_info = modules.globals.camera_var.get()
    
    # Extract the camera index from the selected string
    if camera_info == "Default Camera":
         modules.globals.camera_index = 0 # default 0
    else:
         camera_index = int(camera_info.split('(')[-1][:-1])
         modules.globals.camera_index = camera_index
    update_camera_resolution()


def get_available_cameras():
    pass # No need to return anything here, handled by the CTkOptionMenu


def weight_wistribution_size(*args):
    size = weight_distribution_size_var.get()
    modules.globals.weight_distribution_size = float(size)

def embedding_weight_size(*args):
    size = embedding_weight_size_var.get()
    modules.globals.embedding_weight_size = float(size)

def position_size(*args):
    size = position_size_var.get()
    modules.globals.position_size = float(size)

def old_embedding_size(*args):
    size = old_embedding_size_var.get()
    modules.globals.old_embedding_weight  = float(size)

def new_embedding_size(*args):
    size = new_embedding_size_var.get()
    modules.globals.new_embedding_weight  = float(size)

def create_preview_image(parent: ctk.CTkToplevel) -> ctk.CTkToplevel:
    global preview_label, preview_slider, topmost_switch, mouth_mask_switch_preview

    preview = ctk.CTkToplevel(parent)
    preview.withdraw()
    preview.title('Image Preview')
    preview.configure()
    preview.protocol('WM_DELETE_WINDOW', lambda: toggle_preview())
    preview.resizable(width=True, height=True)

    preview_label = ctk.CTkLabel(preview, text=None)
    preview_label.pack(fill='y', expand=True)

    preview_slider = ctk.CTkSlider(preview, from_=0, to=0, command=lambda frame_value: update_preview(frame_value))

    return preview

def create_preview(parent: ctk.CTkToplevel) -> ctk.CTkToplevel:
    global preview_label_cam, preview_slider, topmost_switch, mouth_mask_switch_preview

    preview = ctk.CTkToplevel(parent)
    preview.withdraw()
    preview.title('Double Click hide Toolbar. Always Reset Face Tracking When no Faces, Switching Live Video Stream, or New Faces. Face Index (-1) Auto')
    preview.configure()
    preview.protocol('WM_DELETE_WINDOW', lambda: toggle_preview_cam())
    preview.resizable(width=True, height=True)

    # Create a frame for the switches
    switch_frame = ctk.CTkFrame(preview)
    switch_frame.pack(fill='x', padx=10, pady=5)

    # Store the original height of the switch_frame
    switch_frame.update()  # Ensure the frame has been rendered to get its height
    original_height = switch_frame.winfo_height()

    # Add the "Stay on Top" switch
    def toggle_topmost():
        is_topmost = topmost_var.get()
        preview.attributes('-topmost', is_topmost)
        if is_topmost:
            preview.lift()  # Bring window to front

    topmost_var = ctk.BooleanVar(value=False)
    topmost_switch = ctk.CTkSwitch(switch_frame, text='Stay on Top', variable=topmost_var, cursor='hand2',
                                   command=toggle_topmost)
    topmost_switch.pack(side='left', padx=5, pady=5)

    # Initially set the window to stay on top
    # preview.attributes('-topmost', True)

    # Add the "Mouth Mask" switch
    def toggle_mouthmask():
        is_mouthmask = modules.globals.mouth_mask_var.get()
        modules.globals.mouth_mask = is_mouthmask
        if hasattr(modules.globals, 'mouth_mask_switch_root'):
            modules.globals.mouth_mask_switch_preview.select() if is_mouthmask else modules.globals.mouth_mask_switch_preview.deselect()

    mouth_mask_switch_preview = ctk.CTkSwitch(switch_frame, text='Mouth Mask', 
                                              variable=modules.globals.mouth_mask_var, cursor='hand2',
                                              command=toggle_mouthmask)
    mouth_mask_switch_preview.pack(side='left', padx=5, pady=5)

    # Store the switch in modules.globals for access from create_root
    modules.globals.mouth_mask_switch_preview = mouth_mask_switch_preview

    # Add the "Flip X" switch
    def toggle_flipX():
        is_flipX = modules.globals.flipX_var.get()
        modules.globals.flip_x = is_flipX
        if hasattr(modules.globals, 'flipX_switch_preview'):
            modules.globals.flipX_switch_preview.select() if is_flipX else modules.globals.flipX_switch_preview.deselect()

    flipX_switch = ctk.CTkSwitch(switch_frame, text=' Flip X', 
                                 variable=modules.globals.flipX_var, cursor='hand2',
                                 command=toggle_flipX)
    flipX_switch.pack(side='left', padx=5, pady=5)

    # Store the switch in modules.globals for access from create_root
    modules.globals.flipX_switch_preview = flipX_switch

    # Add the "Flip Y" switch
    def toggle_flipY():
        is_flipY = modules.globals.flipY_var.get()
        modules.globals.flip_y = is_flipY
        if hasattr(modules.globals, 'flipY_switch_preview'):
            modules.globals.flipY_switch_preview.select() if is_flipY else modules.globals.flipY_switch_preview.deselect()

    flipY_switch = ctk.CTkSwitch(switch_frame, text=' Flip Y', 
                                 variable=modules.globals.flipY_var, cursor='hand2',
                                 command=toggle_flipY)
    flipY_switch.pack(side='left', padx=5, pady=5)

    # Store the switch in modules.globals for access from create_root
    modules.globals.flipY_switch_preview = flipY_switch

    # Function to handle rotation range changes
    def update_rotation_range(size):
        modules.globals.face_rot_range = int(size)
        modules.globals.rot_range_dropdown_preview.set(size)

    # Create rotation range label
    face_rot_label = ctk.CTkLabel(switch_frame, text=" | Face Rot Range ", font=("Arial", 16))
    face_rot_label.pack(side='left', padx=5, pady=5)

    # Initialize and create rotation range dropdown
    rot_range_dropdown_preview = ctk.CTkOptionMenu(switch_frame, values=["0", "90", "180", "-90"],
                                                   variable=modules.globals.rot_range_var,
                                                   command=update_rotation_range)
    rot_range_dropdown_preview.pack(side='left', padx=5, pady=5)

    # Store the switch in modules.globals for access from create_preview
    modules.globals.rot_range_dropdown_preview = rot_range_dropdown_preview 

    modules.globals.face_index_range = -1  # Initialize to -1
    modules.globals.face_index_var = ctk.StringVar(value="-1") # Initialize the option menu variable

    # Function to handle face range changes
    def update_face_index(size):
        modules.globals.face_index_range = int(size)
        modules.globals.face_index_dropdown_preview.set(size)
        modules.globals.flip_faces = False
        flip_faces_value.set(False)
        modules.globals.both_faces = False
        both_faces_var.set(False)

    # Create face index range label
    face_rot_index = ctk.CTkLabel(switch_frame, text=" | Face Index ", font=("Arial", 16))
    face_rot_index.pack(side='left', padx=5, pady=5)

    # Initialize and create rotation range dropdown
    face_index_dropdown_preview = ctk.CTkOptionMenu(switch_frame, values=["-1","0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
                                                    variable=modules.globals.face_index_var,
                                                    command=update_face_index)
    face_index_dropdown_preview.pack(side='left', padx=5, pady=5)

    # Store the switch in modules.globals for access from create_preview
    modules.globals.face_index_dropdown_preview = face_index_dropdown_preview 

    preview_label_cam = ctk.CTkLabel(preview, text=None)
    preview_label_cam.pack(fill='y', expand=True)

    # Double-click event handling
    is_switch_frame_visible = True

    def on_double_click(event):
        nonlocal is_switch_frame_visible
        if is_switch_frame_visible:
            # Hide the switch_frame by setting its height to 0
            switch_frame.pack_propagate(False)  # Allow manual height adjustment
            switch_frame.configure(height=0)  # Use 'configure' instead of 'config'
        else:
            # Restore the switch_frame to its original height
            switch_frame.pack_propagate(True)  # Restore automatic height adjustment
            switch_frame.configure(height=original_height)  # Use 'configure' instead of 'config'
        is_switch_frame_visible = not is_switch_frame_visible

    preview.bind("<Double-Button-1>", on_double_click)  # Bind double-click event <button class="citation-flag" data-index="2">

    return preview

def update_status(text: str) -> None:
    status_label.configure(text=text)
    ROOT.update()

def update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value

def select_source_path() -> None:
    global RECENT_DIRECTORY_SOURCE, img_ft, vid_ft

    PREVIEW.withdraw()
    PREVIEW_IMAGE.withdraw()
    source_path = ctk.filedialog.askopenfilename(title='select an source image', initialdir=RECENT_DIRECTORY_SOURCE, filetypes=[img_ft])
    if is_image(source_path):
        modules.globals.source_path = source_path
        RECENT_DIRECTORY_SOURCE = os.path.dirname(modules.globals.source_path)
        image = render_image_preview(modules.globals.source_path, (200, 200))
        source_label.configure(image=image)
        if modules.globals.face_tracking:
            clear_face_tracking_data()
    else:
        modules.globals.source_path = None
        source_label.configure(image=None)
        if modules.globals.face_tracking:
            clear_face_tracking_data()

def fliter(*args):
    size = filter_var.get()
    modules.globals.use_pencil_filter=False
    modules.globals.use_ink_filter_white=False
    modules.globals.use_ink_filter_black=False
    modules.globals.use_black_lines=False

    if size=="White Ink":
        modules.globals.use_pencil_filter=False
        modules.globals.use_ink_filter_white=True
        modules.globals.use_ink_filter_black=False
        modules.globals.use_black_lines=True
    if size=="Black Ink":
        modules.globals.use_pencil_filter=False
        modules.globals.use_ink_filter_white=False
        modules.globals.use_ink_filter_black=True
        modules.globals.use_black_lines=False
    if size=="Pencil":
        modules.globals.use_pencil_filter=True
        modules.globals.use_ink_filter_white=False
        modules.globals.use_ink_filter_black=False
        modules.globals.use_black_lines=False


# def swap_faces_paths() -> None:
#     global RECENT_DIRECTORY_SOURCE, RECENT_DIRECTORY_TARGET

#     source_path = modules.globals.source_path
#     target_path = modules.globals.target_path

#     if not is_image(source_path) or not is_image(target_path):
#         return

#     modules.globals.source_path = target_path
#     modules.globals.target_path = source_path

#     RECENT_DIRECTORY_SOURCE = os.path.dirname(modules.globals.source_path)
#     RECENT_DIRECTORY_TARGET = os.path.dirname(modules.globals.target_path)

#     # PREVIEW.withdraw()

#     source_image = render_image_preview(modules.globals.source_path, (200, 200))
#     source_label.configure(image=source_image)

#     target_image = render_image_preview(modules.globals.target_path, (200, 200))
#     target_label.configure(image=target_image)

def select_target_path() -> None:
    global RECENT_DIRECTORY_TARGET, img_ft, vid_ft

    PREVIEW.withdraw()
    PREVIEW_IMAGE.withdraw()
    target_path = ctk.filedialog.askopenfilename(title='select an target image or video', initialdir=RECENT_DIRECTORY_TARGET, filetypes=[img_ft, vid_ft])
    if is_image(target_path):
        modules.globals.target_path = target_path
        RECENT_DIRECTORY_TARGET = os.path.dirname(modules.globals.target_path)
        image = render_image_preview(modules.globals.target_path, (200, 200))
        target_label.configure(image=image)
        if modules.globals.face_tracking:
            clear_face_tracking_data()
            modules.globals.face_tracking = False
            face_tracking_value.set(False)  # Update the switch state
            pseudo_face_var.set(False)  # Update the switch state
            face_tracking()  # Call face_tracking to update UI elements
    elif is_video(target_path):
        modules.globals.target_path = target_path
        RECENT_DIRECTORY_TARGET = os.path.dirname(modules.globals.target_path)
        video_frame = render_video_preview(target_path, (200, 200))
        target_label.configure(image=video_frame)
        if modules.globals.face_tracking:
            clear_face_tracking_data()
    else:
        modules.globals.target_path = None
        target_label.configure(image=None)
        if modules.globals.face_tracking:
            clear_face_tracking_data()

def select_output_path(start: Callable[[], None]) -> None:
    global RECENT_DIRECTORY_OUTPUT, img_ft, vid_ft

    if is_image(modules.globals.target_path):
        output_path = ctk.filedialog.asksaveasfilename(title='save image output file', filetypes=[img_ft], defaultextension='.png', initialfile='output.png', initialdir=RECENT_DIRECTORY_OUTPUT)
    elif is_video(modules.globals.target_path):
        output_path = ctk.filedialog.asksaveasfilename(title='save video output file', filetypes=[vid_ft], defaultextension='.mp4', initialfile='output.mp4', initialdir=RECENT_DIRECTORY_OUTPUT)
    else:
        output_path = None
    if output_path:
        modules.globals.output_path = output_path
        RECENT_DIRECTORY_OUTPUT = os.path.dirname(modules.globals.output_path)
        start()

def check_and_ignore_nsfw(target, destroy: Callable = None) -> bool:
    ''' Check if the target is NSFW.
    TODO: Consider to make blur the target.
    '''
    from numpy import ndarray
    from modules.predicter import predict_image, predict_video, predict_frame
    if type(target) is str: # image/video file path
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif type(target) is ndarray: # frame object
        check_nsfw = predict_frame
    if check_nsfw and check_nsfw(target):
        if destroy: destroy(to_quit=False) # Do not need to destroy the window frame if the target is NSFW
        update_status('Processing ignored!')
        return True
    else: return False


def fit_image_to_size(image, width: int, height: int):
    if width is None and height is None:
      return image
    h, w, _ = image.shape
    ratio_h = 0.0
    ratio_w = 0.0
    if width > height:
        ratio_h = height / h
    else:
        ratio_w = width  / w
    ratio = max(ratio_w, ratio_h)
    new_size = (int(ratio * w), int(ratio * h))
    return cv2.resize(image, dsize=new_size)

def render_image_preview(image_path: str, size: Tuple[int, int]) -> ctk.CTkImage:
    image = Image.open(image_path)
    if size:
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return ctk.CTkImage(image, size=image.size)

def render_video_preview(video_path: str, size: Tuple[int, int], frame_number: int = 0) -> ctk.CTkImage:
    capture = cv2.VideoCapture(video_path)
    if frame_number:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    has_frame, frame = capture.read()
    if has_frame:
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.fit(image, size, Image.LANCZOS)
        return ctk.CTkImage(image, size=image.size)
    capture.release()
    cv2.destroyAllWindows()

def toggle_preview() -> None:
    if PREVIEW_IMAGE.state() == 'normal':
        PREVIEW_IMAGE.withdraw()
    elif PREVIEW.state() == 'normal':
        PREVIEW.withdraw()
    elif modules.globals.source_path and modules.globals.target_path:
        init_preview()
        update_preview()

def toggle_preview_cam() -> None:
    if PREVIEW.state() == 'normal':
        PREVIEW.withdraw()


def init_preview() -> None:
    if is_image(modules.globals.target_path):
        preview_slider.pack_forget()
    if is_video(modules.globals.target_path):
        video_frame_total = get_video_frame_total(modules.globals.target_path)
        preview_slider.configure(to=video_frame_total)
        preview_slider.pack(fill='x')
        preview_slider.set(0)


def update_preview(frame_number: int = 0) -> None:
    if modules.globals.source_path and modules.globals.target_path:
        update_status('Processing...')
        temp_frame = get_video_frame(modules.globals.target_path, frame_number)
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        
        # Initialize variables for the selected face/s image. 
        # Source image can have one face or two faces we simply detect face from left of frame
        # then right of frame. This insures we always have a face to work with
        source_images: List[Face] = []
        if modules.globals.source_path:
           
            source_image = cv2.imread(modules.globals.source_path)
            faces = get_many_faces(source_image)
            if faces:
                # sort faces from left to right then slice max 10
                source_images = sorted(faces, key=lambda face: face.bbox[0])[:10]

        # no face found
        if not source_images:
            print('No face found in source image')
            return
        
        if modules.globals.flip_x:
            temp_frame = cv2.flip(temp_frame, 1)
        if modules.globals.flip_y:
            temp_frame = cv2.flip(temp_frame, 0)

        for frame_processor in get_frame_processors_modules(modules.globals.frame_processors):
            temp_frame = frame_processor.process_frame(source_images,
                temp_frame
            )
        # Get current preview window size
        # current_width = PREVIEW_IMAGE.winfo_width()
        # current_height = PREVIEW_IMAGE.winfo_height()
        temp_frame = fit_image_to_preview(temp_frame, PREVIEW_MAX_WIDTH, PREVIEW_MAX_HEIGHT)
        image = Image.fromarray(cv2.cvtColor(temp_frame, cv2.COLOR_BGR2RGB))
        image = ImageOps.contain(image, (PREVIEW_MAX_WIDTH, PREVIEW_MAX_HEIGHT), Image.LANCZOS)
        image = ctk.CTkImage(image, size=image.size)
        preview_label.configure(image=image)
        update_status('Processing succeed!')
        PREVIEW_IMAGE.deiconify()

def webcam_preview():
    if modules.globals.source_path is None:
        return
    global preview_label, PREVIEW, ROOT, camera
    global first_face_id, second_face_id  # Add these global variables
    global first_face_embedding, second_face_embedding  # Add these global variables

    # Reset face assignments
    first_face_embedding = None
    second_face_embedding = None
    first_face_id = None
    second_face_id = None

    # Reset face assignments
    first_face_embedding = None
    second_face_embedding = None
    # Reset face assignments
    first_face_id = None
    second_face_id = None

    # Set initial size of the preview window
    PREVIEW_WIDTH = 1000
    PREVIEW_HEIGHT = 620
    camera_index = modules.globals.camera_index
    camera = cv2.VideoCapture(camera_index)
    update_camera_resolution()
    # Configure the preview window
    PREVIEW.deiconify()
    PREVIEW.geometry(f"{PREVIEW_WIDTH}x{PREVIEW_HEIGHT}")
    preview_label_cam.configure(width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
    frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
    
    if modules.globals.face_tracking:
        for frame_processor in frame_processors:
            if hasattr(frame_processor, 'reset_face_tracking'):
                    frame_processor.reset_face_tracking()

    # Initialize source_images as a list to store faces
    source_images: List[Face] = []
    if modules.globals.source_path:
        source_image = cv2.imread(modules.globals.source_path)
        faces = get_many_faces(source_image)
        if faces:
            # sort faces from left to right then slice max 6
            source_images = sorted(faces, key=lambda face: face.bbox[0])[:10]
    
    if not source_images:
        print('No face found in source image')
        return
    else:
        # Create the new list of values for the dropdown
        num_faces = len(source_images)
        dropdown_values = ["-1"] + [str(i) for i in range(num_faces)] # Changed from "1"
        
        # Update the dropdown with the new values
        modules.globals.face_index_dropdown_preview.configure(values=dropdown_values)

        #set value back to default value
        modules.globals.face_index_var.set("-1")
        modules.globals.face_index_range = -1

        for frame_processor in frame_processors:
             if hasattr(frame_processor, 'extract_face_embedding'):
                # Extract embeddings for all source faces and store them
                source_embeddings = []
                for face in source_images:
                     source_embeddings.append(frame_processor.extract_face_embedding(face))
                # Set to global variable for face_swapper.txt
                modules.globals.source_face_left_embedding=source_embeddings
                # print('face found in source image')

    # FPS calculation variables
    frame_count = 0
    start_time = time.time()
    fps = 0
    frame_processor.frame_auto_rotation=0
    while camera.isOpened():
        ret, frame = camera.read()
        if not ret:
            break
        temp_frame = frame.copy()
        
        if modules.globals.flip_x:
            temp_frame = cv2.flip(temp_frame, 1)
        if modules.globals.flip_y:
            temp_frame = cv2.flip(temp_frame, 0)
        
        for frame_processor in frame_processors:
            temp_frame = frame_processor.process_frame(source_images, temp_frame)
        
        # # Calculate and display FPS
        frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - start_time
        if elapsed_time > 1:  # Update FPS every second
            fps = frame_count / elapsed_time
            frame_count = 0
            start_time = current_time
        
        #cv2.putText(temp_frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        fps_label.configure(text=f'FPS: {fps:.2f}')
        target_face1_value.configure(text=f': {modules.globals.target_face1_score:.2f}')
        target_face2_value.configure(text=f': {modules.globals.target_face2_score:.2f}')
        target_face3_value.configure(text=f': {modules.globals.target_face3_score:.2f}')
        target_face4_value.configure(text=f': {modules.globals.target_face4_score:.2f}')
        target_face5_value.configure(text=f': {modules.globals.target_face5_score:.2f}')
        target_face6_value.configure(text=f': {modules.globals.target_face6_score:.2f}')
        target_face7_value.configure(text=f': {modules.globals.target_face7_score:.2f}')
        target_face8_value.configure(text=f': {modules.globals.target_face8_score:.2f}')
        target_face9_value.configure(text=f': {modules.globals.target_face9_score:.2f}')
        target_face10_value.configure(text=f': {modules.globals.target_face10_score:.2f}')
        # Get current preview window size
        current_width = PREVIEW.winfo_width()
        current_height = PREVIEW.winfo_height()
        # Resize the processed frame to fit the current preview window size
        temp_frame = fit_image_to_preview(temp_frame, current_width, current_height)
        image = cv2.cvtColor(temp_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image = ctk.CTkImage(image, size=(current_width, current_height))
        preview_label_cam.configure(image=image, width=current_width, height=current_height)
        ROOT.update()
        if PREVIEW.state() == 'withdrawn':
            break
    camera.release()
    PREVIEW.withdraw()

def fit_image_to_preview(image, preview_width, preview_height):
    h, w = image.shape[:2]
    aspect_ratio = w / h

    if preview_width / preview_height > aspect_ratio:
        new_height = preview_height
        new_width = int(new_height * aspect_ratio)
    else:
        new_width = preview_width
        new_height = int(new_width / aspect_ratio)

    resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

    # Create a black canvas of the size of the preview window
    canvas = np.zeros((preview_height, preview_width, 3), dtype=np.uint8)

    # Calculate position to paste the resized image
    y_offset = (preview_height - new_height) // 2
    x_offset = (preview_width - new_width) // 2

    # Paste the resized image onto the canvas
    canvas[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized_image

    return canvas

def update_preview_size(*args):
    global PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT, camera
    size = preview_size_var.get().split('x')
    PREVIEW_DEFAULT_WIDTH = int(size[0])
    PREVIEW_DEFAULT_HEIGHT = int(size[1])
    
    if camera is not None and camera.isOpened():
        update_camera_resolution()
    
    # if PREVIEW.state() == 'normal':
    #     update_preview()

def update_camera_resolution():
    global camera, PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT
    if camera is not None and camera.isOpened():
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, PREVIEW_DEFAULT_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, PREVIEW_DEFAULT_HEIGHT)
        camera.set(cv2.CAP_PROP_FPS, 60)  # You may want to make FPS configurable as well
    
        # set camera with new resolution

        camera_index = modules.globals.camera_index
        camera.release()
        camera = cv2.VideoCapture(camera_index) 
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, PREVIEW_DEFAULT_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, PREVIEW_DEFAULT_HEIGHT)
        camera.set(cv2.CAP_PROP_FPS, 60)  # You may want to make FPS configurable as well

def both_faces(*args):
    size = both_faces_var.get()
    modules.globals.both_faces = size

    modules.globals.many_faces = False
    many_faces_var.set(False)  # Update the many faces switch state

    modules.globals.face_index_range= int(-1)
    modules.globals.face_index_dropdown_preview.set(-1)

    face_index_range=0
def many_faces(*args):
    global face_tracking_value
    size = many_faces_var.get()
    modules.globals.many_faces = size  # Use boolean directly
    if size:  # If many faces is enabled
    #     # Disable face tracking
    #     modules.globals.face_tracking = False
    #     face_tracking_value.set(False)  # Update the switch state

        modules.globals.flip_faces = False
        flip_faces_value.set(False)

        modules.globals.both_faces = False
        both_faces_var.set(False)

        modules.globals.detect_face_right = False
        detect_face_right_value.set(False)

        modules.globals.face_index_range= int(-1)
        modules.globals.face_index_dropdown_preview.set(-1)

        # pseudo_face_var.set(False)  # Update the switch state
        # face_tracking()  # Call face_tracking to update UI elements
    clear_face_tracking_data()

def face_tracking(*args):
    global pseudo_face_switch, stickiness_dropdown, pseudo_threshold_dropdown, clear_tracking_button,pseudo_face_var
    global many_faces_var,embedding_weight_size_dropdown,weight_distribution_size_dropdown,position_size_dropdown
    global old_embedding_size_dropdown,new_embedding_size_dropdown
    
    
    size = face_tracking_value.get()
    modules.globals.face_tracking = size  # Use boolean directly
    modules.globals.face_tracking_value = size

    # if size:  # If face tracking is enabled
    #     # Disable many faces
    #     modules.globals.many_faces = False
    #     many_faces_var.set(False)  # Update the many faces switch state
    
    # Enable/disable UI elements based on face tracking state
    if size:  # If face tracking is enabled
        pseudo_face_switch.configure(state="normal")
        stickiness_dropdown.configure(state="normal")
        pseudo_threshold_dropdown.configure(state="normal")
        clear_tracking_button.configure(state="normal")
        embedding_weight_size_dropdown.configure(state="normal")
        weight_distribution_size_dropdown.configure(state="normal")
        position_size_dropdown.configure(state="normal")
        old_embedding_size_dropdown.configure(state="normal")
        new_embedding_size_dropdown.configure(state="normal")
        
        modules.globals.face_index_range= int(-1)
        modules.globals.face_index_dropdown_preview.set(-1)
    else:  # If face tracking is disabled
        pseudo_face_switch.configure(state="disabled")
        stickiness_dropdown.configure(state="disabled")
        pseudo_threshold_dropdown.configure(state="disabled")
        clear_tracking_button.configure(state="disabled")
        embedding_weight_size_dropdown.configure(state="disabled")
        weight_distribution_size_dropdown.configure(state="disabled")
        position_size_dropdown.configure(state="disabled")
        old_embedding_size_dropdown.configure(state="disabled")
        new_embedding_size_dropdown.configure(state="disabled")
        pseudo_face_var.set(False)  # Update the switch state


    clear_face_tracking_data()

def mask_size(*args):
    size = mask_size_var.get()
    modules.globals.mask_size = int(size)

def mask_down_size(*args):
    size = mask_down_size_var.get()
    modules.globals.mask_down_size = float(size)

def mask_feather_ratio_size(*args):
    size = mask_feather_ratio_var.get()
    modules.globals.mask_feather_ratio = int(size)

def stickyface_size(*args):
    size = stickyface_var.get()
    modules.globals.sticky_face_value = float(size)
    
def flip_faces(*args):
    size = flip_faces_value.get()
    modules.globals.flip_faces = int(size)
    modules.globals.flip_faces_value = True

    modules.globals.many_faces = False
    many_faces_var.set(False)  # Update the many faces switch state
    
    modules.globals.face_index_range= int(-1)
    modules.globals.face_index_dropdown_preview.set(-1)

    if modules.globals.face_tracking:
        clear_face_tracking_data()

def detect_faces_right(*args):
    size = detect_face_right_value.get()
    modules.globals.detect_face_right = int(size)
    modules.globals.detect_face_right_value = True

    modules.globals.many_faces = False
    many_faces_var.set(False)  # Update the many faces switch state
    
    if modules.globals.face_tracking:
        clear_face_tracking_data()


def stickiness_factor_size(*args):
    size = stickyface_var.get()
    modules.globals.sticky_face_value = float(size)

def pseudo_threshold_size(*args):
    size = pseudo_threshold_var.get()
    modules.globals.pseudo_face_threshold = float(size)

def clear_face_tracking_data(*args):
    frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
    for frame_processor in frame_processors:
        if hasattr(frame_processor, 'reset_face_tracking'):
                frame_processor.reset_face_tracking()

def face_rot_size(*args):

    size = rot_range_var.get()
    modules.globals.face_rot_range = int(size)


