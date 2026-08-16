import cv2
import numpy as np
from insightface.app import FaceAnalysis
import os
import time
import threading
import pygame

# -------------------------------
# LOAD INSIGHTFACE MODEL
# -------------------------------
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# -------------------------------
# LOAD DATABASE
# -------------------------------
DB_PATH = "database.npy"
if not os.path.exists(DB_PATH):
    print("ERROR: database.npy not found! Run enroll.py first.")
    exit()
database = list(np.load(DB_PATH, allow_pickle=True))
print(f"Loaded {len(database)} person(s): {[p['name'] for p in database]}")

# -------------------------------
# COSINE SIMILARITY
# -------------------------------
def cosine_similarity(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.dot(a, b))

def identify_face(embedding):
    best_name = "Unknown"
    best_score = 0.0
    for person in database:
        score = cosine_similarity(embedding, person["embedding"])
        if score > best_score:
            best_score = score
            best_name = person["name"]
    if best_score < 0.5:
        return "Unknown", best_score
    return best_name, best_score

# -------------------------------
# AUDIO SETUP — pygame only
# -------------------------------
pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

AUDIO_UNKNOWN = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\1.mp3"
AUDIO_MASK    = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\2.mp3"

sound_unknown = pygame.mixer.Sound(AUDIO_UNKNOWN)
sound_mask    = pygame.mixer.Sound(AUDIO_MASK)

def make_beep(frequency_hz, duration_ms, volume=0.6):
    sample_rate = 44100
    n_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, endpoint=False)
    wave = (np.sin(2 * np.pi * frequency_hz * t) * 32767 * volume).astype(np.int16)
    stereo = np.column_stack([wave, wave])
    return pygame.sndarray.make_sound(stereo)

beep_alarm    = make_beep(1000, 500)
beep_warning  = make_beep(500,  200)
beep_obstruct = make_beep(1200, 300)

audio_unknown_playing = False
audio_mask_playing    = False

def start_unknown_audio():
    global audio_unknown_playing
    if not audio_unknown_playing:
        sound_unknown.play(-1)
        audio_unknown_playing = True

def stop_unknown_audio():
    global audio_unknown_playing
    if audio_unknown_playing:
        sound_unknown.stop()
        audio_unknown_playing = False

def start_mask_audio():
    global audio_mask_playing
    if not audio_mask_playing:
        sound_mask.play(-1)
        audio_mask_playing = True

def stop_mask_audio():
    global audio_mask_playing
    if audio_mask_playing:
        sound_mask.stop()
        audio_mask_playing = False

def play_alarm():
    beep_alarm.play()
    start_unknown_audio()

def play_warning_beep():
    beep_warning.play()
    start_mask_audio()

def play_obstruction_alarm():
    beep_obstruct.play()
    time.sleep(0.38)
    beep_obstruct.play()
    start_mask_audio()

# -------------------------------
# ALARM COOLDOWN
# -------------------------------
last_alarm_time = 0
ALARM_COOLDOWN = 10

# secondary motion threshold
SECONDARY_MOTION_THRESHOLD = 300

# ── BUG 1 FIX: MASK DETECTION THRESHOLDS ─────────────────────
# det_score is RetinaFace confidence in finding face SHAPE
# masks do NOT lower det_score — face shape still visible
# masks lower ArcFace SIMILARITY score — can't match features
# so we detect masks by: high det_score + very low similarity
# MASKED_SIM_THRESHOLD: if best similarity below this = masked face
# UNKNOWN_SIM_THRESHOLD: if similarity in 0.3-0.5 range = unknown person
FACE_QUALITY_THRESHOLD = 0.7    # det_score: below this = face barely visible (hand cover)
MASKED_SIM_THRESHOLD   = 0.30   # similarity: below this + det_score ok = masked
# (similarity 0.30-0.50 = unknown person, above 0.50 = known person)
# ─────────────────────────────────────────────────────────────

# motion-no-face timeout
motion_no_face_start = None
MOTION_NO_FACE_TIMEOUT = 20

# warning state
warning_active     = False
warning_start_time = None
warning_type       = None
WARNING_TIMEOUT    = 15
warning_escalated  = False

# warning beep cooldown
last_warning_beep_time = 0
WARNING_BEEP_INTERVAL  = 3

# ── BUG 3 FIX: warning clear requires sustained all-clear ─────
# once warning starts, authorised person appearing does NOT
# immediately clear it — they must be visible continuously for
# WARNING_CLEAR_HOLD seconds with no masked/unknown present
# this stops: masked person steps back, authorised visible 1s, warning clears
WARNING_CLEAR_HOLD   = 5.0      # seconds of clean authorised view before clearing
all_clear_since      = None     # timestamp when all-clear condition first met
# ─────────────────────────────────────────────────────────────

# ── BUG 2 FIX: time-based unknown detection ───────────────────
# instead of counting frames (slow, depends on CPU speed),
# use wall clock time — if unknown face visible for 1.5s → alarm
# this is consistent regardless of how fast RetinaFace runs
UNKNOWN_TIME_THRESHOLD = 1.1   # seconds of continuous unknown before alarm
unknown_first_seen     = None   # timestamp when unknown face first detected
# ─────────────────────────────────────────────────────────────

# -------------------------------
# BACKGROUND FACE RECOGNITION THREAD
# -------------------------------
latest_frame = None
face_results = []
face_thread_running = False
thread_lock = threading.Lock()

def face_recognition_thread():
    global latest_frame, face_results, face_thread_running
    global last_alarm_time, unknown_first_seen

    while face_thread_running:
        with thread_lock:
            if latest_frame is None:
                time.sleep(0.01)
                continue
            frame_to_process = latest_frame.copy()
            latest_frame = None

        faces = app.get(frame_to_process)
        results = []

        if len(faces) > 0:
            # ── classify each face into one of three categories ───────
            # AUTHORISED: high det_score + similarity >= 0.5
            # MASKED:     high det_score + similarity < 0.30  (face found, features hidden)
            # UNKNOWN:    high det_score + similarity 0.30-0.50 (face found, not in DB)
            # OBSCURED:   low det_score (hand covering, barely a face)

            has_unknown  = False    # clear unknown face present
            has_masked   = False    # masked face present
            all_auth     = True     # every face authorised — starts True, flip if not

            for face in faces:
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                name, score = identify_face(face.embedding)
                det_score = float(face.det_score)

                # ── BUG 1 FIX: reclassify masked faces correctly ──────
                # if det_score is fine but similarity is very low → MASKED
                # override name to "Masked" so we display orange box
                if det_score >= FACE_QUALITY_THRESHOLD and score < MASKED_SIM_THRESHOLD:
                    # face shape found but ArcFace can't read features → mask
                    display_name  = "Masked"
                    display_score = score
                    has_masked    = True
                    all_auth      = False
                elif det_score < FACE_QUALITY_THRESHOLD:
                    # face barely visible at all → obscured
                    display_name  = "Obscured"
                    display_score = det_score
                    has_masked    = True    # treat same as mask for warning logic
                    all_auth      = False
                elif name == "Unknown":
                    # face clear, similarity 0.30-0.50 → genuine unknown
                    display_name  = "UNKNOWN"
                    display_score = score
                    has_unknown   = True
                    all_auth      = False
                else:
                    # authorised
                    display_name  = name
                    display_score = score

                results.append((x1, y1, x2, y2, display_name, display_score, det_score))

            # ── BUG 2 FIX: time-based unknown alarm ───────────────────
            if has_unknown:
                if unknown_first_seen is None:
                    unknown_first_seen = time.time()   # start the clock
                elif time.time() - unknown_first_seen >= UNKNOWN_TIME_THRESHOLD:
                    now = time.time()
                    if now - last_alarm_time > ALARM_COOLDOWN:
                        print(f"ALARM! Unknown face for {UNKNOWN_TIME_THRESHOLD}s.")
                        play_alarm()
                        last_alarm_time = now
            else:
                # no unknown this run — reset clock
                # (known face or masked face — masked handled separately)
                if all_auth:
                    unknown_first_seen = None

        else:
            # no faces at all
            unknown_first_seen = None

        with thread_lock:
            face_results = results

        time.sleep(0.05)

# -------------------------------
# STATE MACHINE
# -------------------------------
STATE = "idle"
last_face_seen = None
NO_FACE_TIMEOUT = 30
face_currently_visible = False
face_thread = None

# -------------------------------
# BUFFER FLUSH
# -------------------------------
def flush_buffer(cap, flush_count=30):
    for _ in range(flush_count):
        cap.grab()

last_read_time = time.time()
LAG_THRESHOLD = 0.5

# -------------------------------
# CAMERA SELECTION
# -------------------------------
RTSP_URL = "rtsp://admin:admin@192.168.1.3:554/avstream/channel=1/stream=0.sdp"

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

# -------------------------------
# CAMERA CONNECT WITH RETRY
# -------------------------------
def connect_camera(url, rtsp=True):
    if rtsp:
        while True:
            print("Connecting to camera...")
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for attempt in range(10):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    print("Camera connected successfully.")
                    return cap, frame
                print(f"  Attempt {attempt + 1}/10 failed, retrying...")
                time.sleep(1)
            print("Could not connect. Retrying in 5 seconds...")
            cap.release()
            time.sleep(5)
    else:
        print("Opening laptop webcam...")
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            print("Webcam opened successfully.")
            return cap, frame
        print("ERROR: Could not open webcam.")
        exit()

cap, prev_frame = connect_camera(RTSP_URL if use_rtsp else None, rtsp=use_rtsp)
cv2.namedWindow("IP Camera Feed", cv2.WINDOW_NORMAL)

small_prev = cv2.resize(prev_frame, (640, 360))
prev_gray = cv2.cvtColor(small_prev, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

# -------------------------------
# MAIN LOOP
# -------------------------------
while True:

    now = time.time()
    if use_rtsp and now - last_read_time > LAG_THRESHOLD:
        flush_buffer(cap, flush_count=30)

    if use_rtsp:
        for _ in range(3):
            cap.grab()

    ret, frame = cap.read()
    last_read_time = time.time()

    if not ret or frame is None or frame.size == 0:
        print("Lost camera connection. Reconnecting...")
        cap.release()
        cap, prev_frame = connect_camera(RTSP_URL if use_rtsp else None, rtsp=use_rtsp)
        small_prev = cv2.resize(prev_frame, (640, 360))
        prev_gray = cv2.cvtColor(small_prev, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)
        last_read_time = time.time()
        continue

    # --------------------------------
    # MOTION DETECTION — unchanged
    # --------------------------------
    small_frame = cv2.resize(frame, (640, 360))
    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    frame_diff = cv2.absdiff(prev_gray, gray)
    thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    motion_detected = False
    for contour in contours:
        if cv2.contourArea(contour) > 1500:
            motion_detected = True
            break

    secondary_motion = False
    if STATE != "idle":
        for contour in contours:
            if cv2.contourArea(contour) > SECONDARY_MOTION_THRESHOLD:
                secondary_motion = True
                break

    # --------------------------------
    # STATE MACHINE
    # --------------------------------
    if STATE == "idle":
        if motion_detected:
            STATE = "motion"
            with thread_lock:
                face_results = []
            face_currently_visible = False
            motion_no_face_start   = time.time()
            warning_active         = False
            warning_type           = None
            warning_escalated      = False
            all_clear_since        = None
            unknown_first_seen     = None
            print("Motion detected — scanning for face (red dot)")

    elif STATE == "motion":
        if not face_thread_running:
            face_thread_running = True
            face_thread = threading.Thread(target=face_recognition_thread, daemon=True)
            face_thread.start()

        with thread_lock:
            latest_frame    = frame.copy()
            current_results = list(face_results)

        if len(current_results) > 0:
            STATE = "face"
            last_face_seen       = time.time()
            face_currently_visible = True
            motion_no_face_start = None
            print("Face found — tracking (yellow dot)")
        else:
            if not motion_detected:
                face_thread_running = False
                with thread_lock:
                    face_results = []
                    latest_frame = None
                STATE = "idle"
                face_currently_visible = False
                motion_no_face_start   = None
                unknown_first_seen     = None
                if not warning_active and not warning_escalated:
                    stop_unknown_audio()
                    stop_mask_audio()
                print("No face and no motion — back to idle")

            elif motion_detected:
                if motion_no_face_start is None:
                    motion_no_face_start = time.time()
                time_no_face = time.time() - motion_no_face_start
                if time_no_face >= MOTION_NO_FACE_TIMEOUT:
                    now = time.time()
                    if now - last_alarm_time > ALARM_COOLDOWN:
                        print(f"ALARM! Motion for {MOTION_NO_FACE_TIMEOUT}s with no face.")
                        play_obstruction_alarm()
                        last_alarm_time = now
                        motion_no_face_start = time.time()

    elif STATE == "face":
        with thread_lock:
            latest_frame    = frame.copy()
            current_results = list(face_results)

        if len(current_results) > 0:
            last_face_seen         = time.time()
            face_currently_visible = True

            # check what types of faces are in frame right now
            has_masked_now = any(
                name in ("Masked", "Obscured")
                for (_, _, _, _, name, _, _) in current_results
            )
            has_unknown_now = any(
                name == "UNKNOWN"
                for (_, _, _, _, name, _, _) in current_results
            )
            all_authorised_now = not has_masked_now and not has_unknown_now

            # ── MASK WARNING LOGIC ────────────────────────────────────
            if has_masked_now:
                all_clear_since = None   # reset clear timer, threat present

                if not warning_active and not warning_escalated:
                    warning_active     = True
                    warning_start_time = time.time()
                    warning_type       = "mask"
                    print("Mask detected — 15s warning started")

                if warning_active and not warning_escalated:
                    now = time.time()
                    if now - last_warning_beep_time > WARNING_BEEP_INTERVAL:
                        play_warning_beep()
                        last_warning_beep_time = now

                    if time.time() - warning_start_time >= WARNING_TIMEOUT:
                        now = time.time()
                        if now - last_alarm_time > ALARM_COOLDOWN:
                            print("ALARM! Mask not removed within 15 seconds.")
                            play_alarm()
                            last_alarm_time = now
                        warning_escalated = True
                        warning_active    = False

            elif has_unknown_now:
                all_clear_since = None   # reset clear timer, threat present

            # ── BUG 3 FIX: sustained clear check ─────────────────────
            # only clear warning if ALL faces authorised for 5 continuous secs
            # this stops masked person stepping back briefly from clearing warning
            elif all_authorised_now and (warning_active or warning_escalated):
                if all_clear_since is None:
                    all_clear_since = time.time()
                    print("All faces clear — starting clear hold timer")
                elif time.time() - all_clear_since >= WARNING_CLEAR_HOLD:
                    warning_active    = False
                    warning_escalated = False
                    warning_type      = None
                    all_clear_since   = None
                    unknown_first_seen = None
                    stop_mask_audio()
                    stop_unknown_audio()
                    print("Warning cleared — authorised for 5s continuously")
            else:
                all_clear_since = None

        else:
            face_currently_visible = False
            all_clear_since        = None   # no faces, can't confirm clear

            if secondary_motion:
                # something in frame but no face detected
                # warning timer keeps running if active — do not reset
                if warning_active and not warning_escalated:
                    now = time.time()
                    if now - last_warning_beep_time > WARNING_BEEP_INTERVAL:
                        play_warning_beep()
                        last_warning_beep_time = now

                    if time.time() - warning_start_time >= WARNING_TIMEOUT:
                        now = time.time()
                        if now - last_alarm_time > ALARM_COOLDOWN:
                            print("ALARM! Face not shown within 15 seconds.")
                            play_obstruction_alarm()
                            last_alarm_time = now
                        warning_escalated = True
                        warning_active    = False

            else:
                # no face, no motion — only 30s timeout clears everything
                time_since_face = time.time() - last_face_seen
                if time_since_face >= NO_FACE_TIMEOUT:
                    face_thread_running = False
                    with thread_lock:
                        face_results = []
                        latest_frame = None
                    STATE              = "idle"
                    unknown_first_seen = None
                    all_clear_since    = None
                    warning_active     = False
                    warning_escalated  = False
                    warning_type       = None
                    stop_unknown_audio()
                    stop_mask_audio()
                    print(f"No face for {NO_FACE_TIMEOUT}s — back to idle")

    # --------------------------------
    # DRAW FACE BOXES — unchanged
    # --------------------------------
    with thread_lock:
        draw_results = list(face_results)

    for result in draw_results:
        x1, y1, x2, y2, name, score, det_score = result

        if name in ("Masked", "Obscured"):
            box_color = (0, 165, 255)    # orange
            label = f"{name} ({score:.2f})"
        elif name == "UNKNOWN":
            box_color = (0, 0, 255)      # red
            label = f"UNKNOWN ({score:.2f})"
        else:
            box_color = (0, 255, 0)      # green
            label = f"{name} ({score:.2f})"

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(frame,
                      (x1, y1 - label_size[1] - 10),
                      (x1 + label_size[0], y1),
                      box_color, -1)
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if warning_active and not warning_escalated and warning_start_time is not None:
        time_left = max(0, int(WARNING_TIMEOUT - (time.time() - warning_start_time)))
        h = frame.shape[0]
        warn_text  = f"WARNING: Remove mask / show face — {time_left}s"
        warn_color = (0, 165, 255)
        cv2.rectangle(frame, (0, h - 60), (frame.shape[1], h), (20, 20, 20), -1)
        cv2.putText(frame, warn_text, (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, warn_color, 2)

    # show "holding clear" indicator when counting down before clearing warning
    if all_clear_since is not None:
        hold_left = max(0, WARNING_CLEAR_HOLD - (time.time() - all_clear_since))
        h = frame.shape[0]
        cv2.putText(frame, f"Verifying... {hold_left:.1f}s",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 180), 2)

    # --------------------------------
    # STATUS DOT — unchanged
    # --------------------------------
    if STATE == "motion":
        cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)
        cv2.circle(frame, (30, 30), 12, (0, 0, 180), 2)

    elif STATE == "face":
        cv2.circle(frame, (30, 30), 12, (0, 215, 255), -1)
        cv2.circle(frame, (30, 30), 12, (0, 180, 210), 2)

        if not face_currently_visible and last_face_seen is not None:
            seconds_left = max(0, int(NO_FACE_TIMEOUT - (time.time() - last_face_seen)))
            cv2.putText(frame, f"No face: {seconds_left}s",
                        (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)

    # --------------------------------
    # DISPLAY + EXIT — unchanged
    # --------------------------------
    cv2.imshow("IP Camera Feed", frame)
    prev_gray = gray

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break
    if cv2.getWindowProperty("IP Camera Feed", cv2.WND_PROP_VISIBLE) < 1:
        break

# clean up
face_thread_running = False
stop_unknown_audio()
stop_mask_audio()
pygame.mixer.quit()
cap.release()
cv2.destroyAllWindows()