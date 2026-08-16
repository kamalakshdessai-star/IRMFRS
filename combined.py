import cv2
import pygame
import os
import numpy as np
import time
import threading
import onnxruntime as ort
from insightface.app import FaceAnalysis
from ultralytics import YOLO
import open_clip
import torch
from PIL import Image
import http.server
import socketserver

_HEADLESS = os.environ.get("HEADLESS") == "1"

if _HEADLESS:
    import tempfile
    _FRAME_OUT = os.path.join(tempfile.gettempdir(), "detect_frame.jpg")
else:
    _FRAME_OUT = None
    
# ── MJPEG SERVER (FOR WEB UI) ─────────────────────────────────────────
mjpeg_frame = None
mjpeg_lock = threading.Lock()

class MJPEGHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass # Suppress logs
    def do_GET(self):
        if self.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            while True:
                with mjpeg_lock:
                    if mjpeg_frame is None:
                        f = None
                    else:
                        f = cv2.resize(mjpeg_frame, (854, 480))
                if f is not None:
                    ret, jpeg = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 60])
                    if ret:
                        try:
                            self.wfile.write(b'--FRAME\r\n')
                            self.send_header('Content-Type', 'image/jpeg')
                            self.send_header('Content-Length', str(len(jpeg)))
                            self.end_headers()
                            self.wfile.write(jpeg.tobytes())
                            self.wfile.write(b'\r\n')
                        except Exception:
                            break
                time.sleep(0.04)

def start_mjpeg_server():
    try:
        server = socketserver.ThreadingTCPServer(('0.0.0.0', 5001), MJPEGHandler)
        server.serve_forever()
    except:
        pass

if _HEADLESS:
    threading.Thread(target=start_mjpeg_server, daemon=True, name="MJPEG").start()


RTSP_URL        = "rtsp://admin:admin@192.168.1.11:554/avstream/channel=1/stream=0.sdp"
MODEL_PATH      = "best_model_quantized.onnx"
YOLO_MODEL_PATH = "yolov8n.pt"

print("\n--- SELECT CAMERA ---")
print("  1 — IP Camera (RTSP)")
print("  2 — Laptop Webcam")
print("---------------------")

while True:
    choice = input("Enter 1 or 2: ").strip()
    if choice == "1":
        use_rtsp = True
        print("Using IP Camera (RTSP)\n")
        break
    elif choice == "2":
        use_rtsp = False
        print("Using Laptop Webcam\n")
        break
    else:
        print("Invalid choice. Please enter 1 or 2.")

# ── SPOOF CONSTANTS (DO NOT TOUCH) ────────────────────────────────────
ANALYSE_SECS    = 5.0
SPOOF_VOTE_FRAC = 0.55
SPOOF_RAW_THR   = 0.55
IOU_MATCH_THR   = 0.30
PROCESS_WIDTH   = 640
DET_SIZE        = (320, 320)
PAD_SCALES      = [0.15, 0.30]
MAX_FACES       = 4

# ── NEW FEATURE CONSTANTS ─────────────────────────────────────────────
PERSON_DET_CONF     = 0.20
YOLO_INTERVAL       = 0.15    # seconds between YOLO runs
YOLO_STABLE_WINDOW = 5   # frames to vote over before committing count
_yolo_count_history = []

# Blockage — full-frame check
CLIP_BLOCK_INTERVAL = 1.5
CLIP_BLOCK_THR      = 0.60


# Face covering — runs on YOLO person box (upper body)
CLIP_COVER_INTERVAL = 0.8
CLIP_COVER_THR      = 0.58

# CLIP spoof consultant
CLIP_SPOOF_INTERVAL = 1.0
CLIP_SPOOF_UNCERTAIN_LOW  = 0.49
CLIP_SPOOF_UNCERTAIN_HIGH = 0.55
CLIP_SPOOF_MIN_SECS = 4.0
CLIP_SPOOF_WEIGHT   = 0.15


STATE                  = "idle"
state_lock             = threading.Lock()
last_face_seen         = None
face_currently_visible = False
motion_no_face_start   = None
warning_active         = False
warning_start_time     = None
warning_type           = None
warning_escalated      = False
last_warning_beep_time = 0
all_clear_since        = None
unknown_first_seen     = None
last_alarm_time        = 0
prev_gray              = None

cover_warning_active    = False
cover_warning_start_ts  = None
cover_warning_escalated = False

ALARM_COOLDOWN             = 5
SECONDARY_MOTION_THRESHOLD = 300
FACE_QUALITY_THRESHOLD     = 0.7
MASKED_SIM_THRESHOLD       = 0.30
MOTION_NO_FACE_TIMEOUT     = 10
WARNING_TIMEOUT            = 10
WARNING_BEEP_INTERVAL      = 3
WARNING_CLEAR_HOLD         = 5.0
UNKNOWN_TIME_THRESHOLD     = 1.1
NO_FACE_TIMEOUT            = 15

arcface_results = []
arcface_lock    = threading.Lock()

capture_ready = threading.Event()

_prev_person_count = 0
_prev_face_count   = 0
SNAPSHOT_DIR       = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)


SUS_DIR          = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\sus images"
os.makedirs(SUS_DIR, exist_ok=True)

session_images        = []   # list of file paths captured this session
session_start_ts      = None
session_clean         = True  # stays True only if single person + arcface ok + no spoof
session_person_entered = False

# ── CHANGE 4: 3-second refresh interval ───────────────────────────────
REFRESH_INTERVAL = 3.0

# ── CHANGE 1: CLIP direct spoof threshold ─────────────────────────────
CLIP_SPOOF_DIRECT_THR = 0.70

BLOCK_PROMPTS = [
    "a normal clear view of a room or corridor",
    "a camera lens that is blocked or covered",
]

COVER_PROMPTS = [
    "a person with a fully visible unobstructed face",
    "a person whose face is covered by a helmet mask or hand",
]

SPOOF_CLIP_PROMPTS = [
    "a real human face looking at a camera",
    "a person holding a phone showing a face photo",
    "a printed photograph of a face held up to a camera",
    "a face on a screen being shown to a camera",
]

# ── LOAD ALL MODELS ───────────────────────────────────────────────────
print("Loading anti-spoof ONNX model...", flush=True)
session    = ort.InferenceSession(MODEL_PATH,
               providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

print("Loading InsightFace...", flush=True)
app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=DET_SIZE)

print("Loading YOLO...", flush=True)
yolo_model = YOLO(YOLO_MODEL_PATH)
yolo_model.to("cuda")
# Warm up YOLO — triggers CUDA kernel compilation now, not during live stream
print("Warming up YOLO on GPU...", flush=True)
_dummy = np.zeros((480, 640, 3), dtype=np.uint8)
yolo_model(_dummy, verbose=False, classes=[0])
del _dummy
print("YOLO warm-up done", flush=True)

print("Loading CLIP...", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)
clip_model = clip_model.to(device).eval()
clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

print("Pre-computing CLIP text features...", flush=True)
with torch.no_grad():
    block_text_feat = clip_model.encode_text(clip_tokenizer(BLOCK_PROMPTS).to(device))
    block_text_feat = block_text_feat / block_text_feat.norm(dim=-1, keepdim=True)

    cover_text_feat = clip_model.encode_text(clip_tokenizer(COVER_PROMPTS).to(device))
    cover_text_feat = cover_text_feat / cover_text_feat.norm(dim=-1, keepdim=True)

    spoof_clip_feat = clip_model.encode_text(clip_tokenizer(SPOOF_CLIP_PROMPTS).to(device))
    spoof_clip_feat = spoof_clip_feat / spoof_clip_feat.norm(dim=-1, keepdim=True)

print("ALL MODELS LOADED", flush=True)

# ── DATABASE ──────────────────────────────────────────────────────
DB_PATH  = "database.npy"
database = list(np.load(DB_PATH, allow_pickle=True))
print(f"Loaded {len(database)} person(s)")

def cosine_similarity(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    return float(np.dot(a, b))

def identify_face(embedding):
    best_name, best_score = "Unknown", 0.0
    for person in database:
        score = cosine_similarity(embedding, person["embedding"])
        if score > best_score:
            best_score = score; best_name = person["name"]
    return ("Unknown", best_score) if best_score < 0.5 else (best_name, best_score)


# ── pygame audio ──────────────────────────────────────────────────────
pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
AUDIO_UNKNOWN = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\1.mp3"
AUDIO_MASK    = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\2.mp3"
AUDIO_WELCOME  = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\3.mp3"
sound_unknown = pygame.mixer.Sound(AUDIO_UNKNOWN)
sound_mask    = pygame.mixer.Sound(AUDIO_MASK)
sound_welcome  = pygame.mixer.Sound(AUDIO_WELCOME)
audio_welcome_playing = False
_welcome_played_this_session = False   # play once per session, not every frame

def play_welcome():
    global audio_welcome_playing, _welcome_played_this_session
    if not _welcome_played_this_session:
        sound_welcome.play()
        _welcome_played_this_session = True

def make_beep(frequency_hz, duration_ms, volume=0.6):
    sample_rate = 44100
    n_samples   = int(sample_rate * duration_ms / 1000)
    t           = np.linspace(0, duration_ms/1000, n_samples, endpoint=False)
    wave        = (np.sin(2*np.pi*frequency_hz*t)*32767*volume).astype(np.int16)
    return pygame.sndarray.make_sound(np.column_stack([wave, wave]))

beep_alarm    = make_beep(1000, 500)
beep_warning  = make_beep(500,  200)
beep_obstruct = make_beep(1200, 300)
audio_unknown_playing = audio_mask_playing = False

def start_unknown_audio():
    global audio_unknown_playing
    if not audio_unknown_playing: sound_unknown.play(-1); audio_unknown_playing = True

def stop_unknown_audio():
    global audio_unknown_playing
    if audio_unknown_playing: sound_unknown.stop(); audio_unknown_playing = False

def start_mask_audio():
    global audio_mask_playing
    if not audio_mask_playing: sound_mask.play(-1); audio_mask_playing = True

def stop_mask_audio():
    global audio_mask_playing
    if audio_mask_playing: sound_mask.stop(); audio_mask_playing = False

def play_alarm():           beep_alarm.play();    start_unknown_audio()
def play_warning_beep():    beep_warning.play();   start_mask_audio()
def play_obstruction_alarm():
    beep_obstruct.play(); time.sleep(0.38); beep_obstruct.play(); start_mask_audio()

# ── SHARED STATE ──────────────────────────────────────────────────────
capture_frame  = None
capture_lock   = threading.Lock()

detect_payload = None
detect_lock    = threading.Lock()

draw_results   = []
draw_lock      = threading.Lock()

running = threading.Event()
running.set()

yolo_state     = {"count": 0, "boxes": []}
yolo_lock      = threading.Lock()

blockage_state = {"blocked": False, "score": 0.0, "ts": 0.0}
blockage_lock  = threading.Lock()

cover_state    = {"faces": [], "ts": 0.0}
cover_lock     = threading.Lock()

clip_spoof_nudge      = {}
clip_spoof_nudge_lock = threading.Lock()

# ── CHANGE 1: CLIP direct spoof verdict per slot ──────────────────────
clip_spoof_direct      = {}   # {slot_idx: True/False}
clip_spoof_direct_lock = threading.Lock()

# ── CHANGE 3: force YOLO refresh event ────────────────────────────────
yolo_force_refresh = threading.Event()

# ── FACE ACCUMULATOR ──────────────────────────────────────────────────
class FaceAccumulator:
    def __init__(self):
        self.readings   = []
        self.start_time = None
        self.verdict    = None
        self.locked     = False
        self.last_bbox  = None

    def reset(self):
        self.readings   = []
        self.start_time = None
        self.verdict    = None
        self.locked     = False
        self.last_bbox  = None

    def push(self, spoof_prob, bbox, clip_nudge=None):
        self.last_bbox = bbox
        if self.locked:
            return

        now = time.time()
        if self.start_time is None:
            self.start_time = now

        effective_prob = spoof_prob
        if clip_nudge is not None:
            avg = float(np.mean(self.readings)) if self.readings else spoof_prob
            if CLIP_SPOOF_UNCERTAIN_LOW <= avg <= CLIP_SPOOF_UNCERTAIN_HIGH:
                effective_prob = (spoof_prob * (1 - CLIP_SPOOF_WEIGHT)
                                  + clip_nudge * CLIP_SPOOF_WEIGHT)

        self.readings.append(effective_prob)

        elapsed = now - self.start_time
        if elapsed >= ANALYSE_SECS and len(self.readings) >= 3:
            votes        = sum(1 for p in self.readings if p >= SPOOF_RAW_THR)
            self.verdict = "SPOOF" if (votes / len(self.readings)) >= SPOOF_VOTE_FRAC else "OK"
            self.locked  = True

    @property
    def status(self):
        return self.verdict if self.verdict is not None else "analysing"

    @property
    def progress(self):
        if self.start_time is None:
            return 0.0
        return min(1.0, (time.time() - self.start_time) / ANALYSE_SECS)

    @property
    def is_uncertain(self):
        if self.locked or len(self.readings) < 3 or self.start_time is None:
            return False
        if (time.time() - self.start_time) < CLIP_SPOOF_MIN_SECS:
            return False
        avg = float(np.mean(self.readings))
        return CLIP_SPOOF_UNCERTAIN_LOW <= avg <= CLIP_SPOOF_UNCERTAIN_HIGH

accumulators = [FaceAccumulator() for _ in range(MAX_FACES)]

# ── IoU FACE TRACKER ──────────────────────────────────────────────────
def iou(a, b):
    ix1 = max(a[0], b[0]);  iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]);  iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)

def match_faces_to_accumulators(bboxes):
    active_slots = [i for i, a in enumerate(accumulators) if a.last_bbox is not None]
    free_slots   = [i for i, a in enumerate(accumulators) if a.last_bbox is None]
    assigned     = {}
    used_acc     = set()

    for bi, bbox in enumerate(bboxes):
        best_iou  = IOU_MATCH_THR
        best_slot = None
        for ai in active_slots:
            if ai in used_acc:
                continue
            score = iou(bbox, accumulators[ai].last_bbox)
            if score > best_iou:
                best_iou  = score
                best_slot = ai
        if best_slot is not None:
            assigned[bi] = best_slot
            used_acc.add(best_slot)

    for bi in range(len(bboxes)):
        if bi not in assigned:
            if free_slots:
                slot = free_slots.pop(0)
            else:
                slot = next(i for i in range(MAX_FACES) if i not in used_acc)
                accumulators[slot].reset()
            assigned[bi] = slot
            used_acc.add(slot)

    for ai in active_slots:
        if ai not in used_acc:
            accumulators[ai].reset()

    return [assigned[bi] for bi in range(len(bboxes))]

# ── CLIP IMAGE ENCODE HELPER ──────────────────────────────────────────
def clip_encode_image(bgr_frame):
    img   = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
    img_t = clip_preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = clip_model.encode_image(img_t)
        return feat / feat.norm(dim=-1, keepdim=True)

def clip_classify(img_feat, text_feat):
    with torch.no_grad():
        logits = (100.0 * img_feat @ text_feat.T).softmax(dim=-1)
    return logits[0].cpu().numpy()

# ── SPOOF MODEL HELPERS ───────────────────────────────────────────────
def softmax(x):
    ex = np.exp(x - np.max(x))
    return ex / (np.sum(ex) + 1e-9)

def preprocess(crop_bgr):
    img = cv2.resize(crop_bgr, (128, 128), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)

def infer_one(crop_bgr):
    x   = preprocess(crop_bgr)
    out = np.asarray(session.run(None, {input_name: x})[0]).squeeze().astype(np.float32)
    p   = out if (np.all(out >= 0) and np.all(out <= 1)
                  and abs(float(np.sum(out)) - 1.0) < 0.2) else softmax(out)
    return float(p[0]), float(p[1])

def multiscale_spoof(frame, x1, y1, x2, y2):
    fh, fw    = frame.shape[:2]
    bw, bh    = x2 - x1, y2 - y1
    spoof_sum = n = 0
    for pad in PAD_SCALES:
        px  = int(bw * pad);  py  = int(bh * pad)
        cx1 = max(0, x1-px);  cy1 = max(0, y1-py)
        cx2 = min(fw, x2+px); cy2 = min(fh, y2+py)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        _, s = infer_one(crop)
        spoof_sum += s;  n += 1
    return (spoof_sum / n) if n else 0.5

def scale_bbox(sx1, sy1, sx2, sy2, sw, sh, fw, fh):
    sx = fw / sw;  sy = fh / sh
    return (max(0, min(fw-1, int(sx1*sx))), max(0, min(fh-1, int(sy1*sy))),
            max(0, min(fw-1, int(sx2*sx))), max(0, min(fh-1, int(sy2*sy))))

def draw_progress_bar(img, x1, y2, x2, progress, color):
    bar_y1 = y2 + 4;  bar_y2 = bar_y1 + 6
    filled = int((x2 - x1) * progress)
    cv2.rectangle(img, (x1, bar_y1), (x2, bar_y2), (60, 60, 60), -1)
    if filled > 0:
        cv2.rectangle(img, (x1, bar_y1), (x1 + filled, bar_y2), color, -1)

# ── THREAD 1 — CAPTURE ────────────────────────────────────────────────
def capture_thread():
    global capture_frame

    def connect():
        if use_rtsp:
            while running.is_set():
                cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FPS, 25)
                ret, f = cap.read()
                if ret and f is not None:
                    print("RTSP CONNECTED", flush=True)
                    return cap
                cap.release()
                print("RTSP reconnecting...", flush=True)
                time.sleep(2)
            return None
        else:
            print("Opening webcam...", flush=True)
            cap = cv2.VideoCapture(0)
            ret, f = cap.read()
            if ret and f is not None:
                print("Webcam CONNECTED", flush=True)
                return cap
            print("Webcam failed to open.", flush=True)
            return None

    cap = connect()
    if cap is None:
        return
    # Flush buffer built up during model loading
    for _ in range(60):
        cap.grab()
    capture_ready.set()
    while running.is_set():
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Stream lost, reconnecting...", flush=True)
            cap.release()
            cap = connect()
            if cap is None:
                break
            continue
        with capture_lock:
            capture_frame = frame
        # Write raw frame immediately so GUI viewer never shows a blank screen
        if _HEADLESS and _FRAME_OUT:
            try:
                cv2.imwrite(_FRAME_OUT, frame)
            except Exception:
                pass
    cap.release()

# ── THREAD 2 — FACE DETECTION ─────────────────────────────────────────
def detection_thread():
    global detect_payload
    last_frame = None

    while running.is_set():
        if not capture_ready.is_set():
            time.sleep(0.1); continue
        with capture_lock:
            frame = capture_frame
        if frame is None or frame is last_frame:
            time.sleep(0.01)
            continue
        last_frame = frame

        fh, fw  = frame.shape[:2]
        scale_w = PROCESS_WIDTH / fw
        if scale_w < 1.0:
            small = cv2.resize(frame, (PROCESS_WIDTH, int(fh * scale_w)),
                               interpolation=cv2.INTER_LINEAR)
        else:
            small = frame

        faces  = app.get(small)
        sh, sw = small.shape[:2]
        bboxes = []
        for face in faces[:MAX_FACES]:
            sx1, sy1, sx2, sy2 = face.bbox.astype(int)
            sx1=max(0,min(sw-1,sx1)); sy1=max(0,min(sh-1,sy1))
            sx2=max(0,min(sw-1,sx2)); sy2=max(0,min(sh-1,sy2))
            x1,y1,x2,y2 = scale_bbox(sx1,sy1,sx2,sy2,sw,sh,fw,fh)
            if x2 > x1 and y2 > y1:
                bboxes.append((x1, y1, x2, y2))

        with detect_lock:
            detect_payload = (frame.copy(), bboxes)

        time.sleep(0.05)

# ── THREAD 3 — SPOOF INFERENCE ────────────────────────────────────────
# CHANGE 1: appends slot index to each result tuple for CLIP spoof overlay
def spoof_thread():
    global draw_results
    last_payload = None
    

    last_run = 0.0
    while running.is_set():
        if time.time() - last_run < 0.3:
            time.sleep(0.02); continue
        with detect_lock:
            payload = detect_payload
        if payload is None or payload is last_payload:
            time.sleep(0.01)
            continue
        last_payload = payload
        last_run = time.time()
        last_run     = time.time()

        frame, bboxes = payload
        slot_indices  = match_faces_to_accumulators(bboxes)

        results = []
        for bbox, slot in zip(bboxes, slot_indices):
            x1, y1, x2, y2 = bbox
            spoof_p = multiscale_spoof(frame, x1, y1, x2, y2)

            with clip_spoof_nudge_lock:
                clip_nudge = clip_spoof_nudge.get(slot, None)

            acc = accumulators[slot]
            acc.push(spoof_p, bbox, clip_nudge=clip_nudge)

            status   = acc.status
            progress = acc.progress

            if status == "analysing":
                box_color = (0, 200, 255)
                label     = None
                bar_color = (0, 200, 255)
            elif status == "SPOOF":
                box_color = (0, 0, 255)
                label     = "SPOOF"
                bar_color = (0, 0, 255)
            else:
                box_color = (0, 200, 0)
                label     = None
                bar_color = (0, 200, 0)

            # CHANGE 1: include slot so display can apply CLIP direct verdict
            results.append((x1, y1, x2, y2, label, box_color, bar_color, progress, status, slot))

        with draw_lock:
            draw_results = results

# ── THREAD 4 — YOLO PERSON COUNT ──────────────────────────────────────
# CHANGE 3 + 4: force-refresh on event; also hard-refresh every REFRESH_INTERVAL
def yolo_count_thread():
    last_run = 0.0

    while running.is_set():
        if not capture_ready.is_set():
            time.sleep(0.1); continue
        now = time.time()

        # CHANGE 3 & 4: force a fresh detection either on event or every 3s
        if yolo_force_refresh.is_set():
            last_run = 0.0
            yolo_force_refresh.clear()

        if time.time() - last_run < YOLO_INTERVAL:
            time.sleep(0.02)
            continue

        with capture_lock:
            frame = capture_frame
        if frame is None:
            time.sleep(0.05)
            continue

        fh, fw = frame.shape[:2]
        count  = 0
        boxes  = []
        seen   = []

        # Run on full frame + right half crop to catch background persons
        # Right half is where background person sits in this fisheye setup
        rh_x  = fw // 2
        crops = [
            (frame,              0,    0),    # full frame
            (frame[:, rh_x:],   rh_x, 0),    # right half — background person
        ]

        for crop_frame, ox, oy in crops:
            res = yolo_model(crop_frame, verbose=False, classes=[0])
            for r in res:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if conf < PERSON_DET_CONF:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    # Offset back to full-frame coordinates
                    x1,y1,x2,y2 = (int(x1)+ox, int(y1)+oy,
                                   int(x2)+ox, int(y2)+oy)
                    dup = False
                    for (ex1,ey1,ex2,ey2,_) in seen:
                        ix    = max(0, min(x2,ex2)-max(x1,ex1))
                        iy    = max(0, min(y2,ey2)-max(y1,ey1))
                        inter = ix * iy
                        if inter / max(1,(x2-x1)*(y2-y1)) > 0.30 or \
                           inter / max(1,(ex2-ex1)*(ey2-ey1)) > 0.30:
                            dup = True; break
                    box_w        = x2 - x1
                    box_h        = y2 - y1
                    clip_left    = max(0, -x1)
                    clip_right   = max(0, x2 - fw)
                    clip_top     = max(0, -y1)
                    clip_bottom  = max(0, y2 - fh)
                    clipped_frac = (clip_left + clip_right) / max(1, box_w) + \
                                   (clip_top + clip_bottom) / max(1, box_h)
                    if not dup and clipped_frac < 0.60:
                        boxes.append((x1,y1,x2,y2,conf))
                        seen.append((x1,y1,x2,y2,conf))
                        count += 1

        MIN_AREA = (fw * fh) * 0.003
        boxes  = [(x1,y1,x2,y2,c) for (x1,y1,x2,y2,c) in boxes
                  if (x2-x1)*(y2-y1) >= MIN_AREA]
        count  = len(boxes)

        # Vote over last N frames — only commit count when stable
        _yolo_count_history.append(count)
        if len(_yolo_count_history) > YOLO_STABLE_WINDOW:
            _yolo_count_history.pop(0)
        stable_count = max(set(_yolo_count_history),
                           key=_yolo_count_history.count)
        with yolo_lock:
            yolo_state["count"] = stable_count
            yolo_state["boxes"] = boxes[:stable_count]
        last_run = time.time()
        

# ── THREAD 5 — CLIP: BLOCKAGE + FACE COVER + SPOOF DIRECT ────────────
# CHANGE 1: added section 5c — CLIP spoof on every face crop, direct verdict
# CHANGE 4: resets all CLIP timers every REFRESH_INTERVAL for a fresh reading
def clip_thread():
    last_block      = 0.0
    last_cover      = 0.0
    last_spoof_clip = 0.0
    last_refresh    = time.time()   # CHANGE 4

    while running.is_set():
        if not capture_ready.is_set():
            time.sleep(0.1); continue
        now      = time.time()
        did_work = False

        # ── CHANGE 4: reset all CLIP timers every 3s ──────────────────
        if now - last_refresh >= REFRESH_INTERVAL:
            last_block      = 0.0
            last_cover      = 0.0
            last_spoof_clip = 0.0
            last_refresh    = now

        # ── 5a. Camera blockage (full frame) ──────────────────────────
        if now - last_block >= CLIP_BLOCK_INTERVAL:
            with capture_lock:
                frame = capture_frame
            if frame is not None:
                probs        = clip_classify(clip_encode_image(frame), block_text_feat)
                blocked_prob = float(probs[1])
                blocked      = blocked_prob >= CLIP_BLOCK_THR
                with blockage_lock:
                    blockage_state["blocked"] = blocked
                    blockage_state["score"]   = blocked_prob
                    blockage_state["ts"]      = time.time()
                last_block = time.time()
                did_work   = True

        # ── 5b. Face covering (per YOLO person box) ───────────────────
        if now - last_cover >= CLIP_COVER_INTERVAL:
            with yolo_lock:
                person_boxes = list(yolo_state["boxes"])
            with capture_lock:
                frame = capture_frame
            if frame is not None and person_boxes:
                fh, fw = frame.shape[:2]
                new_covers = []
                for (px1, py1, px2, py2, _conf) in person_boxes:
                    box_h   = py2 - py1
                    head_y2 = min(fh, py1 + int(box_h * 0.45))
                    crop    = frame[py1:head_y2, px1:px2]
                    if crop.size == 0:
                        continue
                    probs      = clip_classify(clip_encode_image(crop), cover_text_feat)
                    cover_prob = float(probs[1])
                    is_covered = cover_prob >= CLIP_COVER_THR
                    new_covers.append((px1, py1, px2, py2, is_covered, cover_prob))
                with cover_lock:
                    cover_state["faces"] = new_covers
                    cover_state["ts"]    = time.time()
                last_cover = time.time()
                did_work   = True

        # ── 5c. CLIP spoof — direct verdict per face crop ─────────────
        # CHANGE 1: runs on ALL face crops (not just uncertain ones).
        # If CLIP spoof prob > CLIP_SPOOF_DIRECT_THR → flag slot directly
        # so display can show "SPOOF" immediately regardless of accumulator.
        if now - last_spoof_clip >= CLIP_SPOOF_INTERVAL:
            with detect_lock:
                payload = detect_payload
            with draw_lock:
                current_results = list(draw_results)
            if payload is not None and current_results:
                frame, _ = payload
                fh, fw   = frame.shape[:2]
                for r in current_results:
                    slot = r[-1]   # slot index appended in spoof_thread
                    x1, y1, x2, y2 = r[0], r[1], r[2], r[3]
                    crop = frame[max(0, y1):min(fh, y2), max(0, x1):min(fw, x2)]
                    if crop.size == 0:
                        continue
                    probs          = clip_classify(clip_encode_image(crop), spoof_clip_feat)
                    spoof_clip_prob = float(sum(probs[1:]))   # all non-real prompts
                    # Store nudge for accumulator
                    with clip_spoof_nudge_lock:
                        clip_spoof_nudge[slot] = spoof_clip_prob
                    # Store direct verdict for display (CHANGE 1)
                    with clip_spoof_direct_lock:
                        clip_spoof_direct[slot] = spoof_clip_prob >= CLIP_SPOOF_DIRECT_THR
            last_spoof_clip = time.time()
            did_work        = True

        if not did_work:
            time.sleep(0.05)

# ── THREAD 6: ARCFACE ────────────
def arcface_thread():
    global arcface_results
    last_run = 0.0
    while running.is_set():
        with state_lock:
            if STATE != "face":
                time.sleep(0.1); continue
        if time.time() - last_run < 0.5:
            time.sleep(0.05); continue
        with draw_lock:   current_results = list(draw_results)
        with detect_lock: payload = detect_payload
        if not current_results or payload is None:
            time.sleep(0.05); continue
        frame, _ = payload; fh, fw = frame.shape[:2]
        new_arc  = []
        for r in current_results:
            x1,y1,x2,y2,label,_,_,_,status,slot = r
            if status == "analysing": continue
            crop  = frame[max(0,y1):min(fh,y2), max(0,x1):min(fw,x2)]
            if crop.size == 0: continue
            faces = app.get(crop)
            if not faces: continue
            face      = faces[0]
            det_score = float(face.det_score)
            name, score = identify_face(face.embedding)
            if det_score >= FACE_QUALITY_THRESHOLD and score < MASKED_SIM_THRESHOLD:
                display_name = "Masked"
            elif det_score < FACE_QUALITY_THRESHOLD:
                display_name = "Obscured"
            elif name == "Unknown":
                display_name = "UNKNOWN"
            else:
                display_name = name
            new_arc.append((x1,y1,x2,y2,display_name,score,det_score))
        with arcface_lock:
            arcface_results = new_arc
        last_run = time.time()           

# ── START ALL FIVE THREADS ────────────────────────────────────────────
threading.Thread(target=capture_thread,    daemon=True, name="Capture").start()
threading.Thread(target=detection_thread,  daemon=True, name="Detection").start()
threading.Thread(target=spoof_thread,      daemon=True, name="Spoof").start()
threading.Thread(target=yolo_count_thread, daemon=True, name="YOLO").start()
threading.Thread(target=clip_thread,       daemon=True, name="CLIP").start()
threading.Thread(target=arcface_thread, daemon=True, name="ArcFace").start()
# ── MAIN — DISPLAY ────────────────────────────────────────────────────
if not _HEADLESS:
    cv2.namedWindow("SECURITY MONITOR", cv2.WINDOW_NORMAL)
prev_time  = time.time()
disp_frame = None

while True:

    with capture_lock:
        raw = capture_frame
    if raw is not None:
        disp_frame = raw.copy()

    if disp_frame is None:
        if not _HEADLESS:
            if cv2.waitKey(30) & 0xFF in (27, ord('q')):
                break
        else:
            time.sleep(0.04)
        continue

    display = disp_frame.copy()
    fh, fw  = display.shape[:2]

    # Motion detection
    small_frame = cv2.resize(display, (640, 360))
    gray        = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    gray        = cv2.GaussianBlur(gray, (21,21), 0)
    motion_detected  = False
    secondary_motion = False
    if prev_gray is not None:
        diff       = cv2.absdiff(prev_gray, gray)
        thresh     = cv2.dilate(cv2.threshold(diff,25,255,cv2.THRESH_BINARY)[1],None,2)
        contours,_ = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) > 1500: motion_detected = True; break
        with state_lock: cs = STATE
        if cs != "idle":
            for c in contours:
                if cv2.contourArea(c) > SECONDARY_MOTION_THRESHOLD:
                    secondary_motion = True; break
    prev_gray = gray


    with state_lock: current_state = STATE
    now_t = time.time()
    with yolo_lock: yolo_count = yolo_state["count"]

    if current_state == "idle":
        if motion_detected or yolo_count > 0:
            with state_lock: STATE = "motion"
            motion_no_face_start = now_t
            print("Motion — scanning (red dot)")

    elif current_state == "motion":
        with detect_lock:
            has_face = detect_payload is not None and len(detect_payload[1]) > 0
        if yolo_count > 0 and has_face:
            with state_lock: STATE = "face"
            last_face_seen = now_t; face_currently_visible = True
            print("Face found (yellow dot)")
        elif not motion_detected and yolo_count == 0:
            with state_lock: STATE = "idle"
            stop_unknown_audio(); stop_mask_audio()

    elif current_state == "face":
        with arcface_lock: arc = list(arcface_results)
        # Also count faces waiting for arcface (spoof done but no arc result yet)
        with draw_lock: spoof_done = [r for r in draw_results if r[8] != "analysing"]
        unverified_count = max(0, len(spoof_done) - len(arc))

        if arc or unverified_count > 0:
            last_face_seen = now_t; face_currently_visible = True
            has_masked  = any(n in ("Masked","Obscured") for (_,_,_,_,n,_,_) in arc)
            has_unknown = any(n == "UNKNOWN"             for (_,_,_,_,n,_,_) in arc)
            # Timer runs if ANY face is problematic OR any face not yet verified
            all_auth    = not has_masked and not has_unknown and unverified_count == 0
            if has_masked:
                all_clear_since = None
                if not warning_active and not warning_escalated:
                    warning_active=True; warning_start_time=now_t; warning_type="mask"
                if warning_active and not warning_escalated:
                    if now_t - last_warning_beep_time > WARNING_BEEP_INTERVAL:
                        play_warning_beep(); last_warning_beep_time = now_t
                    if now_t - warning_start_time >= WARNING_TIMEOUT:
                        if now_t - last_alarm_time > ALARM_COOLDOWN:
                            play_alarm(); last_alarm_time = now_t
                        warning_escalated=True; warning_active=False
            elif has_unknown:
                all_clear_since = None
                if unknown_first_seen is None: unknown_first_seen = now_t
                elif now_t - unknown_first_seen >= UNKNOWN_TIME_THRESHOLD:
                    if now_t - last_alarm_time > ALARM_COOLDOWN:
                        play_alarm(); last_alarm_time = now_t
            # ── WELCOME: single known person, spoof clear, no threats ──
            if (all_auth
                    and cur_count == 1
                    and len(arc) == 1
                    and unverified_count == 0
                    and not warning_active
                    and not warning_escalated
                    and not cover_warning_active
                    and not cover_warning_escalated):
                with blockage_lock:
                    _not_blocked = not blockage_state["blocked"]
                with draw_lock:
                    _no_spoof = all(r[4] != "SPOOF" for r in draw_results)
                if _not_blocked and _no_spoof:
                    play_welcome()
            elif all_auth and (warning_active or warning_escalated):
                unknown_first_seen = None
                if all_clear_since is None: all_clear_since = now_t
                elif now_t - all_clear_since >= WARNING_CLEAR_HOLD:
                    warning_active=warning_escalated=False; all_clear_since=None
                    stop_mask_audio(); stop_unknown_audio()
            else:
                all_clear_since = None
                if all_auth: unknown_first_seen = None
        else:
            face_currently_visible = False
            if last_face_seen and now_t - last_face_seen >= NO_FACE_TIMEOUT:
                with state_lock: STATE = "idle"
                warning_active=warning_escalated=False
                stop_unknown_audio(); stop_mask_audio()


    # ── 1. Spoof boxes ────────────────────────────────────────────────
    with draw_lock:
        current_spoof = list(draw_results)

    # CHANGE 1: snapshot CLIP direct verdicts
    with clip_spoof_direct_lock:
        clip_direct_snap = dict(clip_spoof_direct)

    for (x1, y1, x2, y2, label, box_color, bar_color, progress, status, slot) in current_spoof:
        # CHANGE 1: if CLIP directly says spoof override label/color
        if clip_direct_snap.get(slot, False) and status != "OK" and status != "analysing":
            label     = "SPOOF"
        elif clip_direct_snap.get(slot, False) and status == "analysing":
            label     = "SPOOF?"
            box_color = (0, 140, 255)
            box_color = (0, 0, 255)
            bar_color = (0, 0, 255)

        thickness = 3 if (status == "SPOOF" or label == "SPOOF") else 2
        cv2.rectangle(display, (x1, y1), (x2, y2), box_color, thickness)
        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(display, (x1, y1-th-14), (x1+tw+6, y1), box_color, -1)
            cv2.putText(display, label, (x1+3, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if status == "analysing" and label != "SPOOF":
            draw_progress_bar(display, x1, y2, x2, progress, bar_color)

    # ── 2. Face covering labels (CLIP per-person) ─────────────────────    
    with cover_lock:
        current_covers = list(cover_state["faces"]) if (time.time() - cover_state["ts"]) < 1.5 else []

    for (px1, py1, px2, py2, is_covered, cover_prob) in current_covers:
        if is_covered:
            lbl = "FACE COVERED"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            my = py1 - 6
            if my - th - 4 < 0:
                my = py1 + th + 10
            cv2.rectangle(display, (px1, my-th-4), (px1+tw+6, my+4), (0, 100, 220), -1)
            cv2.putText(display, lbl, (px1+3, my),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # ── 3. YOLO person boxes — completely independent ─────────────────
    with yolo_lock:
        cur_count = yolo_state["count"]
        cur_boxes = list(yolo_state["boxes"])

    face_count = len(current_spoof)

    # Draw YOLO boxes exactly as detected, no logic touching them
    for (x1, y1, x2, y2, conf) in cur_boxes:
        cv2.rectangle(display, (x1, y1), (x2, y2), (255, 140, 0), 2)
        cv2.putText(display, f"Person {conf:.2f}", (x1, max(0, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 140, 0), 2)

    # Fallback: YOLO missed everyone — draw synthesised box from face bbox
    # This is purely visual, cur_count stays as YOLO reported
    if cur_count == 0 and face_count > 0:
        cur_count = face_count   # update count for banner logic below
        for (x1, y1, x2, y2, _l, _bc, _barc, _pr, _st, _sl) in current_spoof:
            face_h = y2 - y1
            px1 = max(0,  x1 - int(face_h * 0.3))
            py1 = max(0,  y1 - int(face_h * 0.1))
            px2 = min(fw, x2 + int(face_h * 0.3))
            py2 = min(fh, y2 + int(face_h * 2.5))
            cv2.rectangle(display, (px1, py1), (px2, py2), (255, 140, 0), 2)
            cv2.putText(display, "Person 1.00", (px1, max(0, py1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 140, 0), 2)

    # Final count: take whichever is higher — faces or YOLO
    cur_count     = max(cur_count, face_count)
    covered_count = cur_count - face_count

    banner_y1 = fh - 96
    banner_y2 = fh - 48

    # Check CLIP face covered signal
    clip_cover_active = any(is_cov for (_,_,_,_,is_cov,_) in current_covers)

    if covered_count > 0 or clip_cover_active:
        # Start cover warning timer
        if not cover_warning_active and not cover_warning_escalated:
            cover_warning_active   = True
            cover_warning_start_ts = now_t
        # Play mask audio beep every WARNING_BEEP_INTERVAL during countdown
        if cover_warning_active and not cover_warning_escalated:
            if now_t - last_warning_beep_time > WARNING_BEEP_INTERVAL:
                play_warning_beep(); last_warning_beep_time = now_t

        time_left_cover = max(0, int(WARNING_TIMEOUT - (now_t - cover_warning_start_ts))) \
                          if cover_warning_start_ts else WARNING_TIMEOUT

        if cover_warning_active and not cover_warning_escalated:
            if now_t - cover_warning_start_ts >= WARNING_TIMEOUT:
                if now_t - last_alarm_time > ALARM_COOLDOWN:
                    play_obstruction_alarm(); last_alarm_time = now_t
                # Switch from mask audio to unknown audio — same as RetinaFace logic
                stop_mask_audio()
                start_unknown_audio()
                cover_warning_escalated = True; cover_warning_active = False

        cv2.rectangle(display, (0, banner_y1), (fw, banner_y2), (0, 80, 180), -1)
        cv2.putText(display,
            f"FACE COVERED: {covered_count} undetected — alarm in {time_left_cover}s",
            (12, banner_y2 - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    else:
        if cover_warning_active or cover_warning_escalated:
            cover_warning_active    = False
            cover_warning_start_ts  = None
            cover_warning_escalated = False
            stop_mask_audio()
            stop_unknown_audio()
        cv2.rectangle(display, (0, banner_y1), (fw, banner_y2), (0, 150, 0), -1)
        cv2.putText(display,
            f"NORMAL: All persons identified",
            (12, banner_y2 - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    
    # ── 4. Blockage banner at bottom ──────────────────────────────────
    with blockage_lock:
        _block_age  = time.time() - blockage_state["ts"]
        is_blocked  = blockage_state["blocked"] and _block_age < 2.0
        block_score = blockage_state["score"]

    if is_blocked:
        cv2.rectangle(display, (0, fh-48), (fw, fh), (0, 0, 180), -1)
        cv2.putText(display, f"CAMERA BLOCKED  {block_score:.2f}",
                    (12, fh-14), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    # ── 5. Status panel ───────────────────────────────────────────────
    now       = time.time()
    fps       = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now
    for i, txt in enumerate([f"FPS: {fps:.0f}",
                              f"PERSONS: {cur_count}",
                              f"FACES:   {face_count}"]):
        cv2.putText(display, txt, (10, 30 + i*28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # ArcFace boxes
    with arcface_lock: arc_draw = list(arcface_results)
    for (x1,y1,x2,y2,name,score,_) in arc_draw:
        col = (0,165,255) if name in ("Masked","Obscured") else \
              (0,0,255)   if name=="UNKNOWN" else (0,255,0)
        lbl = f"{name} ({score:.2f})"
        cv2.rectangle(display,(x1,y1),(x2,y2),col,2)
        (tw,th),_=cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.7,2)
        cv2.rectangle(display,(x1,y1-th-10),(x1+tw,y1),col,-1)
        cv2.putText(display,lbl,(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    # Warning banner
    if warning_active and not warning_escalated and warning_start_time:
        tl = max(0,int(WARNING_TIMEOUT-(time.time()-warning_start_time)))
        cv2.rectangle(display,(0,fh-130),(fw,fh-96),(20,20,20),-1)
        cv2.putText(display,f"WARNING: Remove mask — {tl}s",
                    (12,fh-104),cv2.FONT_HERSHEY_SIMPLEX,0.85,(0,165,255),2)

    # Status dot
    h, w = display.shape[:2]
    with state_lock: dot=STATE
    if dot=="motion":
        cv2.circle(display,(w-90,90),12,(0,0,255),-1)
    elif dot=="face":
        cv2.circle(display,(w-90,90),12,(0,215,255),-1)
        if not face_currently_visible and last_face_seen:
            secs=max(0,int(NO_FACE_TIMEOUT-(time.time()-last_face_seen)))
            cv2.putText(display,f"No face:{secs}s",(w-190,140),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,215,255),2)


    # Snapshot on count increase        
    snap_ts = time.strftime("%Y%m%d_%H%M%S")

    # ── DEMI STORAGE — active only when person present ─────────────
    # Session starts on first person detection
    if cur_count > 0 and not session_person_entered:
        session_person_entered = True
        session_images         = []
        session_clean          = True
        print("Session started")

    # While person present: capture on count increase
    if session_person_entered and cur_count > 0:
        if cur_count > _prev_person_count:
            path = f"{SNAPSHOT_DIR}/demi_{cur_count}p_{snap_ts}.jpg"
            cv2.imwrite(path, display)
            session_images.append(path)
            print(f"Demi capture: {cur_count} person(s)")
        if face_count > _prev_face_count:
            path = f"{SNAPSHOT_DIR}/demi_{face_count}f_{snap_ts}.jpg"
            cv2.imwrite(path, display)
            session_images.append(path)

        # Mark dirty conditions
        if warning_escalated:       session_clean = False
        if cover_warning_escalated: session_clean = False
        with blockage_lock:
            if blockage_state["blocked"]: session_clean = False
        with draw_lock:
            for r in draw_results:
                if r[4] == "SPOOF": session_clean = False
        if cur_count > 1: session_clean = False

    _prev_person_count = cur_count
    _prev_face_count   = face_count

    # ── Session close: person left frame ──────────────────────────
    if session_person_entered and cur_count == 0:
        if session_images:
            with arcface_lock: final_arc = list(arcface_results)

            # Clean = got arcface positive + no threats
            got_arcface  = len(final_arc) > 0
            all_known    = got_arcface and all(
                n not in ("Masked","Obscured","UNKNOWN")
                for (_,_,_,_,n,_,_) in final_arc
            )

            if session_clean and all_known:
                # Known clean person → move to snapshots
                dest = SNAPSHOT_DIR
                print(f"Session CLEAN — moving {len(session_images)} to snapshots")
            else:
                # Unknown/threat/left before verified → sus
                dest = SUS_DIR
                print(f"Session SUSPICIOUS — moving {len(session_images)} to sus images")

            for img_path in session_images:
                if os.path.exists(img_path):
                    os.replace(img_path, os.path.join(dest, os.path.basename(img_path)))

        # Reset
        session_images         = []
        session_person_entered = False
        session_clean          = True
        _welcome_played_this_session = False   # allow welcome on next session
        with arcface_lock: arcface_results = []

    if not _HEADLESS:
        cv2.imshow("SECURITY MONITOR", display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break
        if cv2.getWindowProperty("SECURITY MONITOR", cv2.WND_PROP_VISIBLE) < 1:
            break
    else:
        try:
            cv2.imwrite(_FRAME_OUT, display)
        except Exception:
            pass
        with mjpeg_lock:
            mjpeg_frame = display.copy()
        # Consistent 25 FPS target — sleep only the remaining time
        _elapsed = time.time() - prev_time
        _sleep   = max(0.0, 0.04 - _elapsed)
        if _sleep > 0:
            time.sleep(_sleep)

stop_unknown_audio()
stop_mask_audio()
pygame.mixer.quit()
running.clear()
if not _HEADLESS:
    cv2.destroyAllWindows()
