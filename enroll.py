import cv2
import numpy as np
from insightface.app import FaceAnalysis
import os
import time
import threading
import http.server
import socketserver
import sys

_HEADLESS = os.environ.get("HEADLESS") == "1"

if _HEADLESS:
    import tempfile, queue as _cmdq, threading as _thr
    _FRAME_OUT_E = os.path.join(tempfile.gettempdir(), "enroll_frame.jpg")
    _cmd_q = _cmdq.Queue()
    # NOTE: stdin reader starts AFTER camera selection — see below
else:
    _FRAME_OUT_E = None
    _cmd_q = None

# ── MJPEG SERVER (FOR WEB UI) ─────────────────────────────────────────
mjpeg_frame = None
mjpeg_lock = threading.Lock()

class MJPEGHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args): pass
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
        server = socketserver.ThreadingTCPServer(('0.0.0.0', 5002), MJPEGHandler)
        server.serve_forever()
    except:
        pass

if _HEADLESS:
    threading.Thread(target=start_mjpeg_server, daemon=True, name="MJPEG").start()

# -------------------------------
# LOAD INSIGHTFACE MODEL
# -------------------------------
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# -------------------------------
# LOAD EXISTING DATABASE
# -------------------------------
DB_PATH = "database.npy"
if os.path.exists(DB_PATH):
    database = list(np.load(DB_PATH, allow_pickle=True))
    print(f"Loaded existing database with {len(database)} people.")
else:
    database = []
    print("No existing database found. Starting fresh.")

# -------------------------------
# CAMERA SELECTION — ask at startup
# this runs in terminal BEFORE opencv window opens
# so input() is safe here (no freeze)
# -------------------------------
RTSP_URL = "rtsp://admin:admin@192.168.1.11:554/avstream/channel=1/stream=0.sdp"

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

# Start stdin command reader NOW — after input() for camera is done
if _HEADLESS:
    def _stdin_reader():
        for line in sys.stdin:
            _cmd_q.put(line.strip())
    _thr.Thread(target=_stdin_reader, daemon=True).start()
    
# -------------------------------
# CAMERA CONNECT
# rtsp gets retry logic (network can be flaky)
# webcam just opens directly (always local)
# -------------------------------
def connect_rtsp(url):
    while True:
        print("Connecting to IP camera...")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for attempt in range(10):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                print("IP camera connected successfully.")
                return cap, frame
            print(f"  Attempt {attempt + 1}/10 failed, retrying...")
            time.sleep(1)
        print("Could not connect. Retrying in 5 seconds...")
        cap.release()
        time.sleep(5)

def connect_webcam():
    print("Opening laptop webcam...")
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if ret and frame is not None and frame.size > 0:
        print("Webcam opened successfully.")
        return cap, frame
    print("ERROR: Could not open webcam. Check if it is connected.")
    exit()

# connect to whichever camera was chosen
if use_rtsp:
    cap, _ = connect_rtsp(RTSP_URL)
else:
    cap, _ = connect_webcam()

if not _HEADLESS:
    cv2.namedWindow("Enrollment", cv2.WINDOW_NORMAL)

# -------------------------------
# STATES
# "live"    — streaming, waiting for C
# "typing"  — face captured, user types name on screen
# "confirm" — showing saved confirmation for 1.5 sec
# -------------------------------
mode = "live"
typed_name = ""
captured_frame = None
captured_bbox = None
pending_embedding = None

print("--- ENROLLMENT MODE ---")
print("Press C to capture | Type name on screen | Enter to save | Esc to cancel | Q to quit")
print("-----------------------------------------------------------------------\n")

while True:

    # -----------------------------------------------
    # LIVE MODE
    # -----------------------------------------------
    if mode == "live":

        if use_rtsp:
            # discard buffered frames to stay lag-free (rtsp only)
            for _ in range(3):
                cap.grab()

        ret, frame = cap.read()

        if not ret or frame is None or frame.size == 0:
            if use_rtsp:
                print("Lost connection. Reconnecting...")
                cap.release()
                cap, _ = connect_rtsp(RTSP_URL)
            else:
                print("Webcam read failed.")
            continue

        display = frame.copy()
        cv2.putText(display, "Press C to capture",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(display, f"People enrolled: {len(database)}",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

        # show which camera is active in top right
        cam_label = "IP Camera" if use_rtsp else "Webcam"
        cv2.putText(display, cam_label,
                    (display.shape[1] - 180, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        if not _HEADLESS:
            cv2.imshow("Enrollment", display)
        else:
            try:
                cv2.imwrite(_FRAME_OUT_E, display)
            except Exception:
                pass

    # -----------------------------------------------
    # TYPING MODE — frozen frame, type name on screen
    # -----------------------------------------------
    elif mode == "typing":

        display = captured_frame.copy()

        if captured_bbox is not None:
            x1, y1, x2, y2 = captured_bbox
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        h, w = display.shape[:2]
        cv2.rectangle(display, (0, h - 80), (w, h), (30, 30, 30), -1)
        cv2.putText(display, "Enter name: " + typed_name + "|",
                    (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(display, "ENTER to save   ESC to cancel",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        if not _HEADLESS:
            cv2.imshow("Enrollment", display)
        else:
            try:
                cv2.imwrite(_FRAME_OUT_E, display)
            except Exception:
                pass

    # -----------------------------------------------
    # CONFIRM MODE
    # -----------------------------------------------
    elif mode == "confirm":
        cv2.imshow("Enrollment", display)
        cv2.waitKey(1500)
        mode = "live"
        typed_name = ""
        captured_frame = None
        captured_bbox = None
        pending_embedding = None
        continue

    # -----------------------------------------------
    # KEY HANDLING
    # -----------------------------------------------
    if not _HEADLESS:
        key = cv2.waitKey(1) & 0xFF
    else:
        key = -1
        try:
            cmd = _cmd_q.get_nowait()
            if cmd == "CAPTURE":
                key = ord('c')
            elif cmd.startswith("SAVE:"):
             # inject name then Enter
                typed_name = cmd[5:]
                key = 13
            elif cmd == "CANCEL":
                key = 27
            elif cmd == "QUIT":
                key = ord('q')
        except Exception:
            pass

    # ── LIVE MODE KEYS ──
    if mode == "live":

        if key == ord('c') or key == ord('C'):

            # grab fresh frames before capture
            if use_rtsp:
                for _ in range(5):
                    cap.grab()

            ret, snap = cap.read()

            if not ret or snap is None:
                print("Capture failed. Try again.")
                continue

            faces = app.get(snap)

            if len(faces) == 0:
                msg = snap.copy()
                cv2.putText(msg, "No face detected! Try again.",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                cv2.imshow("Enrollment", msg)
                cv2.waitKey(1200)
                continue

            if len(faces) > 1:
                msg = snap.copy()
                cv2.putText(msg, "Multiple faces! Only 1 person in frame.",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                cv2.imshow("Enrollment", msg)
                cv2.waitKey(1200)
                continue

            bbox = faces[0].bbox.astype(int)
            captured_frame = snap.copy()
            captured_bbox = (bbox[0], bbox[1], bbox[2], bbox[3])
            pending_embedding = faces[0].embedding
            typed_name = ""
            mode = "typing"
            print("Face captured! Type name on the window and press Enter.")

        elif key == ord('q') or key == ord('Q'):
            break

    # ── TYPING MODE KEYS ──
    elif mode == "typing":

        if key == 13:  # ENTER
            name = typed_name.strip()
            if name == "":
                print("Name is empty — not saved.")
                mode = "live"
                continue

            existing_names = [p["name"] for p in database]
            if name in existing_names:
                for person in database:
                    if person["name"] == name:
                        person["embeddings"].append(pending_embedding)
                        person["embedding"] = np.mean(person["embeddings"], axis=0)
                        print(f"Added photo for {name}. Total: {len(person['embeddings'])} photo(s)")
            else:
                database.append({
                    "name": name,
                    "embedding": pending_embedding,
                    "embeddings": [pending_embedding]
                })
                print(f"Enrolled {name} successfully!")

            # confirmation screen
            display = captured_frame.copy()
            x1, y1, x2, y2 = captured_bbox
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(display, f"Saved: {name}",
                        (x1, y1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            mode = "confirm"

        elif key == 27:  # ESC
            print("Cancelled.")
            mode = "live"
            typed_name = ""

        elif key == 8:  # BACKSPACE
            typed_name = typed_name[:-1]

        elif 32 <= key <= 126:  # any printable character
            typed_name += chr(key)

        elif key == ord('q') or key == ord('Q'):
            break

# -------------------------------
# SAVE AND EXIT
# -------------------------------
np.save(DB_PATH, database)
print(f"\nDatabase saved to {DB_PATH}")
print(f"Total people enrolled: {len(database)}")
for person in database:
    print(f"  - {person['name']} ({len(person['embeddings'])} photo(s))")

cap.release()
if not _HEADLESS:
    cv2.destroyAllWindows()