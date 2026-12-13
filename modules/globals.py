import os
from typing import List, Dict

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(ROOT_DIR, 'workflow')

file_types = [
    ('Image', ('*.png','*.jpg','*.jpeg','*.gif','*.bmp')),
    ('Video', ('*.mp4','*.mkv'))
]

source_path = None
target_path = None
output_path = None
frame_processors: List[str] = []
keep_fps = None
keep_audio = None
keep_frames = None
many_faces = None

nsfw_filter = None
video_encoder = None
video_quality = None
live_mirror = None
flip_y = None
flip_x = None
live_resizable = True
max_memory = None
execution_providers: List[str] = []
execution_threads = None
headless = None
log_level = 'error'
fp_ui: Dict[str, bool] = {}
camera_input_combobox = None
webcam_preview_running = False
both_faces = None
flip_faces = None
detect_face_right = None
detect_face_right_value = False
show_target_face_box = None
mouth_mask=False
mask_feather_ratio=8
mask_down_size=0.50
mask_size=1
show_mouth_mask_box=False
flip_faces_value=False
sticky_face_value=0.20
use_pseudo_face = False  # Whether to use pseudo face at all
pseudo_face_threshold = 0.20  # Minimum score to use pseudo face
max_pseudo_face_count = 30  # Maximum number of frames to use pseudo face continuously
face_tracking=False
face_tracking_value=False
target_face1_score=0.00
target_face2_score=0.00
target_face3_score=0.00
target_face4_score=0.00
target_face5_score=0.00
target_face6_score=0.00
target_face7_score=0.00
target_face8_score=0.00
target_face9_score=0.00
target_face10_score=0.00
target_face_left_embedding=None
target_face_right_embedding=None
source_face_left_embedding=None
source_face_right_embedding=None
target_face=False

embedding_weight_size = 0.60
weight_distribution_size=1.00
position_size = 0.40
old_embedding_weight  = 0.90
new_embedding_weight  = 0.10

mouth_mask_switch_preview=None
rot_range_dropdown_preview=None
face_index_dropdown_preview=None
flipX_switch_preview=None
flipY_switch_preview=None
face_rot_range=0
face_index_range=0
isRotatedClockwise=False
isRotatedCounterClockwise=False
isRotated180=False
isRotated0=False
flicker_threshold=0.7
camera_optionmenu=None
camera_var=0
camera_index=0
use_pencil_filter=False
use_ink_filter_white=False
use_ink_filter_black=False
use_black_lines=False

# ---------------- Deep Voice (Fish Audio + Whisper) ----------------
voice_clone_enabled = False     # liga/desliga o clone de voz em tempo real
voice_reference_id = 'f3d8c9889e7d4a6db50b64e619ee6889'  # voz escolhida no fish.audio
voice_input_device = 11          # microfone (fifine)
voice_output_device = 20         # Voicemeeter Input: chega no Voicemeeter e sai pro Discord via B1
                                  # use 15 para tocar direto nos fones EDIFIER
voice_monitor_device = 15        # seus fones (Voicemeeter A1) pra você continuar ouvindo
voice_language = 'pt'           # pt-BR
voice_translate_to = ''         # '' = desligado | 'en' = inglês | 'es' = espanhol

