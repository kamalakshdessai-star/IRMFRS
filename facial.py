import cv2
import numpy as np
import time
import threading
import onnxruntime as ort
from insightface.app import FaceAnalysis
from ultralytics import YOLO
import open_clip
import torch
from PIL import Image

RTSP_URL        = "rtsp://admin:admin@192.168.1.3:554/avstream/channel=1/stream=0.sdp"
MODEL_PATH      = "best_model_quantized.onnx"
YOLO_MODEL_PATH = "yolov8n.pt"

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
        while running.is_set():
            cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, f = cap.read()
            if ret and f is not None:
                print("RTSP CONNECTED", flush=True)
                return cap
            cap.release()
            print("RTSP reconnecting...", flush=True)
            time.sleep(2)
        return None

    cap = connect()
    if cap is None:
        return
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
    cap.release()

# ── THREAD 2 — FACE DETECTION ─────────────────────────────────────────
def detection_thread():
    global detect_payload
    last_frame = None

    while running.is_set():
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
    

    while running.is_set():
        # Throttle — only infer every SPOOF_INTERVAL seconds
        # This frees CPU for YOLO and CLIP between runs
        
        with detect_lock:
            payload = detect_payload
        if payload is None or payload is last_payload:
            time.sleep(0.01)
            continue
        last_payload = payload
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

# ── START ALL FIVE THREADS ────────────────────────────────────────────
threading.Thread(target=capture_thread,    daemon=True, name="Capture").start()
threading.Thread(target=detection_thread,  daemon=True, name="Detection").start()
threading.Thread(target=spoof_thread,      daemon=True, name="Spoof").start()
threading.Thread(target=yolo_count_thread, daemon=True, name="YOLO").start()
threading.Thread(target=clip_thread,       daemon=True, name="CLIP").start()

# ── MAIN — DISPLAY ────────────────────────────────────────────────────
cv2.namedWindow("SECURITY MONITOR", cv2.WINDOW_NORMAL)
prev_time  = time.time()
disp_frame = None

while True:
    with capture_lock:
        raw = capture_frame
    if raw is not None:
        disp_frame = raw.copy()

    if disp_frame is None:
        if cv2.waitKey(30) & 0xFF in (27, ord('q')):
            break
        continue

    display = disp_frame.copy()
    fh, fw  = display.shape[:2]

    # ── 1. Spoof boxes ────────────────────────────────────────────────
    with draw_lock:
        current_spoof = list(draw_results)

    # CHANGE 1: snapshot CLIP direct verdicts
    with clip_spoof_direct_lock:
        clip_direct_snap = dict(clip_spoof_direct)

    for (x1, y1, x2, y2, label, box_color, bar_color, progress, status, slot) in current_spoof:
        # CHANGE 1: if CLIP directly says spoof override label/color
        if clip_direct_snap.get(slot, False) and status != "OK":
            label     = "SPOOF"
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

    if covered_count > 0:
        cv2.rectangle(display, (0, banner_y1), (fw, banner_y2), (0, 80, 180), -1)
        cv2.putText(display,
            f"FACE COVERED: {covered_count} person(s) undetected",
            (12, banner_y2 - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    else:  # when cur_count == face_count
        cv2.rectangle(display, (0, banner_y1), (fw, banner_y2), (0, 150, 0), -1)
        cv2.putText(display,
            f"NORMAL: {covered_count} person(s) undetected",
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

    cv2.imshow("SECURITY MONITOR", display)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break
    if cv2.getWindowProperty("SECURITY MONITOR", cv2.WND_PROP_VISIBLE) < 1:
        break

running.clear()
cv2.destroyAllWindows()
