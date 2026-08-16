import os
import sys
import time
import json
import threading
import subprocess
import urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import webbrowser

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "database.npy")
SCRIPT_DETECT = os.path.join(SCRIPT_DIR, "combined.py")
SCRIPT_ENROLL = os.path.join(SCRIPT_DIR, "enroll.py")
SCRIPT_TELE_BOT = os.path.join(SCRIPT_DIR, "telegram_bot.py")
SCRIPT_TELE_WAT = os.path.join(SCRIPT_DIR, "folder_watcher.py")
SCRIPT_TELE_GEN = os.path.join(SCRIPT_DIR, "pairing_generator.py")

# ── Global State ──────────────────────────────────────────────────────
PROCESSES = {}
PROCESS_RUNNING = {}
LOGS = {
    "detect": [], "enroll": [], "manage": [], 
    "tele_bot": [], "tele_watch": [], "tele_pair": []
}
CURRENT_STREAM_SOURCE = {}

def append_log(key, line):
    LOGS[key].append(line)
    if len(LOGS[key]) > 500:
        LOGS[key].pop(0)

def reader_thread(proc, key):
    try:
        # Read line by line until EOF
        for line in iter(proc.stdout.readline, ''):
            if line:
                append_log(key, line.rstrip('\n'))
    except Exception:
        pass
    PROCESSES[key] = None
    PROCESS_RUNNING[key] = False
    append_log(key, f"[{time.strftime('%H:%M:%S')}] Process ended.")

def start_process(key, script_path, auto_input=None, headless=False):
    if key in PROCESSES and PROCESSES[key] is not None:
        if PROCESSES[key].poll() is None:
            append_log(key, f"[{time.strftime('%H:%M:%S')}] Already running.")
            return False

    if not os.path.exists(script_path):
        append_log(key, f"[ERROR] Script not found: {script_path}")
        return False

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if headless:
        env["HEADLESS"] = "1"

    kwargs = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.PIPE, text=True, bufsize=1, env=env)
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        proc = subprocess.Popen([sys.executable, "-u", script_path], **kwargs)
        PROCESSES[key] = proc
        PROCESS_RUNNING[key] = True

        if auto_input is not None:
            def _send():
                time.sleep(0.6)
                try:
                    proc.stdin.write(auto_input + "\n")
                    proc.stdin.flush()
                except:
                    pass
            threading.Thread(target=_send, daemon=True).start()

        threading.Thread(target=reader_thread, args=(proc, key), daemon=True).start()
        append_log(key, f"[{time.strftime('%H:%M:%S')}] Started (PID {proc.pid})")
        return True
    except Exception as e:
        append_log(key, f"[ERROR] Could not start process: {e}")
        return False

def stop_process(key):
    proc = PROCESSES.get(key)
    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except:
            try:
                proc.kill()
            except:
                pass
    PROCESSES[key] = None
    PROCESS_RUNNING[key] = False
    append_log(key, f"[{time.strftime('%H:%M:%S')}] Stopped.")


# ── Web Server ────────────────────────────────────────────────────────
class APIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Disable default logging to keep terminal clean
        pass

    def _send_json(self, obj):
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode("utf-8"))
        except:
            pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/":
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(os.path.join(SCRIPT_DIR, "MAIN.html"), "rb") as f:
                    self.wfile.write(f.read())
            except Exception as e:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(str(e).encode('utf-8'))
                
        elif path == "/api/status":
            status = {}
            for k in ["detect", "enroll", "tele_bot", "tele_watch", "tele_pair"]:
                status[k] = PROCESS_RUNNING.get(k, False)
            self._send_json(status)
            
        elif path == "/api/logs":
            key = query.get("scene", [""])[0]
            logs = LOGS.get(key, [])
            LOGS[key] = [] # clear after reading (simple streaming)
            self._send_json({"logs": logs})
            
        elif path == "/api/db":
            try:
                if not HAS_NUMPY:
                    self._send_json({"db": [], "error": "numpy not installed"})
                elif not os.path.exists(DB_PATH):
                    self._send_json({"db": [], "error": None})
                else:
                    db = np.load(DB_PATH, allow_pickle=True)
                    res = []
                    for p in db:
                        res.append({"name": p.get("name", "Unknown"), "photos": len(p.get("embeddings", [p.get("embedding")]))})
                    self._send_json({"db": res, "error": None})
            except Exception as e:
                self._send_json({"db": [], "error": str(e)})
                
        elif path == "/video_feed":
            scene = query.get("scene", [""])[0]
            self.mjpeg_stream(scene)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else b""
        data = json.loads(body) if body else {}

        if path == "/api/start":
            scene = data.get("scene")
            cam = data.get("cam", "RTSP Camera")
            rtsp = data.get("rtsp", "")
            
            if scene == "detect":
                CURRENT_STREAM_SOURCE["detect"] = rtsp if cam == "RTSP Camera" else 0
                choice = "1" if cam == "RTSP Camera" else "2"
                start_process("detect", SCRIPT_DETECT, auto_input=choice, headless=True)
            elif scene == "enroll":
                CURRENT_STREAM_SOURCE["enroll"] = rtsp if cam == "RTSP Camera" else 0
                choice = "1" if cam == "RTSP Camera" else "2"
                start_process("enroll", SCRIPT_ENROLL, auto_input=choice)
            elif scene == "tele_bot":
                start_process("tele_bot", SCRIPT_TELE_BOT)
            elif scene == "tele_watch":
                start_process("tele_watch", SCRIPT_TELE_WAT)
            elif scene == "tele_pair":
                start_process("tele_pair", SCRIPT_TELE_GEN)
            self._send_json({"success": True})
            
        elif path == "/api/stop":
            scene = data.get("scene")
            stop_process(scene)
            self._send_json({"success": True})
            
        elif path == "/api/db/delete":
            idx = data.get("index")
            try:
                db = list(np.load(DB_PATH, allow_pickle=True))
                name = db[idx]["name"]
                db.pop(idx)
                np.save(DB_PATH, db)
                append_log("manage", f"[{time.strftime('%H:%M:%S')}] '{name}' deleted.")
                self._send_json({"success": True})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)})
                
        elif path == "/api/db/clear":
            try:
                np.save(DB_PATH, [])
                append_log("manage", f"[{time.strftime('%H:%M:%S')}] Database cleared.")
                self._send_json({"success": True})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)})
        else:
            self.send_response(404)
            self.end_headers()

    def mjpeg_stream(self, scene):
        if not HAS_CV2:
            self.send_response(500)
            self.end_headers()
            return

        source = CURRENT_STREAM_SOURCE.get(scene, 0)
        # Parse source if it's an integer string
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        try:
            self.send_response(200)
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
        except:
            return

        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        try:
            # Loop while the stream is active
            while PROCESS_RUNNING.get(scene, False):
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue
                
                # Resize down to improve MJPEG performance
                frame = cv2.resize(frame, (1024, 576))
                ret, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                if not ret: continue
                
                self.wfile.write(b'--FRAME\r\n')
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg.tobytes())
                self.wfile.write(b'\r\n')
        except Exception:
            pass
        finally:
            cap.release()

if __name__ == "__main__":
    port = 5000
    server = ThreadingHTTPServer(('localhost', port), APIHandler)
    
    # Automatically open the web browser
    url = f"http://localhost:{port}/"
    print(f"Starting Detect web server at {url} ...")
    print("If your browser does not open automatically, please click the link above.")
    print("Press Ctrl+C to quit.")
    
    # Small delay to ensure server is ready
    threading.Timer(1.0, lambda: webbrowser.open_new(url)).start()
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        for k in list(PROCESSES.keys()):
            stop_process(k)
        server.server_close()