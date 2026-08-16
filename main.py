import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
import subprocess
import threading
import cv2 as _cv2
import queue as Queue
import sys
import os
import tempfile as _tempfile
import numpy as np

# ── OPTIONAL DEPS ─────────────────────────────────────────────────────
try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# ── COLOR PALETTE ─────────────────────────────────────────────────────
BG     = "#07111f"
TOPBAR = "#0c1628"
PANEL  = "#0d1b2f"
PANEL2 = "#10233d"
CARD   = "#132845"
TEXT   = "#ecf4ff"
MUTED  = "#93a7c3"

# ── SCRIPT PATHS ──────────────────────────────────────────────────────
# All scripts must live in the same folder as main.py
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
SCRIPT_DETECT   = os.path.join(SCRIPT_DIR, "combined.py")
SCRIPT_ENROLL   = os.path.join(SCRIPT_DIR, "enroll.py")
SCRIPT_TELE_BOT = os.path.join(SCRIPT_DIR, "telegram_bot.py")
SCRIPT_TELE_GEN = os.path.join(SCRIPT_DIR, "pairing_generator.py")
SCRIPT_TELE_WAT = os.path.join(SCRIPT_DIR, "folder_watcher.py")
DB_PATH         = os.path.join(SCRIPT_DIR, "database.npy")


def now_str():
    return datetime.now().strftime("%H:%M:%S")


def style_button(master, text, command, bg, fg=TEXT, width=16):
    return tk.Button(
        master, text=text, command=command,
        bg=bg, fg=fg, activebackground=bg, activeforeground=fg,
        relief="flat", bd=0, padx=12, pady=10,
        font=("Segoe UI", 10, "bold"), cursor="hand2", width=width,
    )


def make_scrollable_frame(parent, bg=BG):
    container = tk.Frame(parent, bg=bg)
    container.pack(fill="both", expand=True)
    canvas    = tk.Canvas(container, bg=bg, highlightthickness=0)
    scrollbar = tk.Scrollbar(container, orient="vertical", command=canvas.yview)
    scrollable = tk.Frame(canvas, bg=bg)
    scrollable.bind("<Configure>",
                    lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=scrollable, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
    canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
    canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
    return scrollable


class ReadOnlyText(tk.Text):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.bind("<Key>", lambda e: "break")
        self.bind("<Control-v>", lambda e: "break")
        self.bind("<Control-V>", lambda e: "break")
        self.bind("<Command-v>", lambda e: "break")
        self.bind("<Button-3>", lambda e: "break")
        self.configure(exportselection=False)


class ConsolePanel(tk.Frame):
    def __init__(self, master, title, initial_lines=None,
                 height=12, width=100, show_entry=True):
        super().__init__(master, bg=PANEL)

        # ── header ────────────────────────────────────────────────────
        header = tk.Frame(self, bg="#0b1425")
        header.pack(fill="x")
        dots = tk.Frame(header, bg="#0b1425")
        dots.pack(side="left", padx=12, pady=8)
        for color in ("#ff5f57", "#febc2e", "#28c840"):
            c = tk.Canvas(dots, width=10, height=10, bg="#0b1425", highlightthickness=0)
            c.pack(side="left", padx=3)
            c.create_oval(1, 1, 9, 9, fill=color, outline=color)
        tk.Label(header, text=title, bg="#0b1425", fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=8)

        # ── body ──────────────────────────────────────────────────────
        body = tk.Frame(self, bg="#09101f")
        body.pack(fill="both", expand=True, padx=1, pady=(1, 0))
        text_wrap = tk.Frame(body, bg="#09101f")
        text_wrap.pack(fill="both", expand=True)
        self.scrollbar = tk.Scrollbar(text_wrap, orient="vertical")
        self.scrollbar.pack(side="right", fill="y")
        self.output = ReadOnlyText(
            text_wrap, height=height, width=width,
            bg="#09101f", fg="#dce8f7", insertbackground=TEXT,
            relief="flat", bd=0, font=("Consolas", 10),
            padx=12, pady=10, wrap="word",
            yscrollcommand=self.scrollbar.set,
        )
        self.output.pack(side="left", fill="both", expand=True)
        self.scrollbar.config(command=self.output.yview)

        # ── entry bar ─────────────────────────────────────────────────
        self.entry          = None
        self.send_btn       = None
        self._send_callback = None

        if show_entry:
            entry_bar = tk.Frame(self, bg=PANEL)
            entry_bar.pack(fill="x", padx=1, pady=(0, 1))
            self.entry = tk.Entry(
                entry_bar, bg="#0a1220", fg=TEXT, insertbackground=TEXT,
                relief="flat", bd=0, font=("Consolas", 10),
            )
            self.entry.pack(side="left", fill="x", expand=True, padx=(0, 8), ipady=8)
            self.entry.bind("<Return>", self._on_enter)
            self.send_btn = tk.Button(
                entry_bar, text="Send", command=self._on_enter,
                bg="#193554", fg=TEXT, activebackground="#24486f",
                activeforeground=TEXT, relief="flat", bd=0,
                padx=16, pady=8, font=("Segoe UI", 10, "bold"), cursor="hand2",
            )
            self.send_btn.pack(side="right")

        if initial_lines:
            for line in initial_lines:
                self.append(line)

    def append(self, line):
        self.output.insert("end", line + "\n")
        self.output.see("end")

    def clear(self):
        self.output.delete("1.0", "end")

    def set_send_callback(self, cb):
        self._send_callback = cb

    def _on_enter(self, event=None):
        if self.entry is None:
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.append(f"> {text}")
        self.entry.delete(0, "end")
        if self._send_callback:
            self._send_callback(text)


class VideoThread:
    import tempfile as _tempfile

_DETECT_FRAME_PATH = os.path.join(_tempfile.gettempdir(), "detect_frame.jpg")
_ENROLL_FRAME_PATH = os.path.join(_tempfile.gettempdir(), "enroll_frame.jpg")


class FrameFileReader:
    """Polls a JPEG file written by the subprocess and pushes frames into a tk.Label."""
    W, H = 1460, 760

    def __init__(self, label, frame_path):
        self._label      = label
        self._path       = frame_path
        self._running    = False
        self._thread     = None

    def start(self):
        # Clear any stale frame from a previous session
        try:
            if os.path.exists(self._path):
                os.remove(self._path)
        except Exception:
            pass
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _run(self):
        import time
        last_mtime = 0
        while self._running:
            try:
                if not os.path.exists(self._path):
                    time.sleep(0.05)
                    continue
                mtime = os.path.getmtime(self._path)
                if mtime != last_mtime:
                    last_mtime = mtime
                    img   = Image.open(self._path).resize(
                        (self.W, self.H), Image.LANCZOS)
                    imgtk = ImageTk.PhotoImage(image=img)
                    self._label.imgtk = imgtk
                    self._label.config(image=imgtk, text="")
            except Exception:
                pass
            time.sleep(0.033)   # ~30 fps polling
        try:
            self._label.config(image="", text="● Stream stopped",
                               fg="#85a6cc", font=("Segoe UI", 14))
        except Exception:
            pass


# Keep VideoThread as alias for webcam-only raw preview (enroll start-preview)
VideoThread = FrameFileReader


# ══════════════════════════════════════════════════════════════════════
class DashboardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Detect")
        self.root.configure(bg=BG)
        self.root.geometry("1700x1000")
        self.root.minsize(1450, 900)

        self.active_scene  = "detect"
        self.tab_buttons   = {}
        self.scenes        = {}

        # ── subprocess state ──────────────────────────────────────────
        self.processes     = {}   # key → Popen | None
        self.stdout_queues = {}   # key → Queue
        self.tele_status_labels = {}

        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self.build_topbar()
        self.build_body()
        self.apply_scene("detect")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── SHUTDOWN ──────────────────────────────────────────────────────
    def _on_close(self):
        for key in list(self.processes.keys()):
            self._stop_process(key)
        self.root.destroy()

    # ══════════════════════════════════════════════════════════════════
    #  SUBPROCESS MANAGEMENT
    # ══════════════════════════════════════════════════════════════════

    def _start_process(self, key, script_path, console, auto_input=None, headless=False, _pair_display=None):
        """Launch script as subprocess; pipe stdout → console panel."""
        if not os.path.exists(script_path):
            console.append(f"[ERROR] Script not found:\n  {script_path}")
            return False

        self._stop_process(key)  # kill any previous run

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        
        if headless:
            env["HEADLESS"] = "1"

        popen_kwargs = dict(
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            proc = subprocess.Popen(
                [sys.executable, "-u", script_path],
                **popen_kwargs
            )
        except Exception as e:
            console.append(f"[ERROR] Could not start process: {e}")
            return False

        self.processes[key] = proc

        # ── send auto_input after a short delay (camera choice etc.) ──
        if auto_input is not None:
            def _send_auto():
                import time
                time.sleep(2.0)
                try:
                    proc.stdin.write(auto_input + "\n")
                    proc.stdin.flush()
                except Exception:
                    pass
            threading.Thread(target=_send_auto, daemon=True).start()

        # ── stdout reader thread ───────────────────────────────────────
        q = Queue.Queue()
        self.stdout_queues[key] = q

        def _reader(p, q):
            try:
                for line in p.stdout:
                    q.put(line.rstrip("\n"))
            except Exception:
                pass
            q.put(None)   # sentinel — process ended

        threading.Thread(
            target=_reader, args=(proc, q),
            daemon=True, name=f"reader-{key}"
        ).start()

        # ── start polling loop ────────────────────────────────────────
        self._poll_output(key, console)
        console.append(f"[{now_str()}] Started (PID {proc.pid})")
        return True

    def _stop_process(self, key):
        """Terminate subprocess gracefully."""
        proc = self.processes.get(key)
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.processes[key] = None

    def _send_stdin(self, key, text):
        """Write a line to subprocess stdin."""
        proc = self.processes.get(key)
        if proc and proc.poll() is None and proc.stdin:
            try:
                proc.stdin.write(text + "\n")
                proc.stdin.flush()
            except Exception:
                pass

    def _poll_output(self, key, console):
        """Drain stdout queue and schedule next poll at 100 ms."""
        q = self.stdout_queues.get(key)
        if q is None:
            return

        finished = False
        try:
            for _ in range(30):          # max 30 lines per tick
                line = q.get_nowait()
                if line is None:
                    proc = self.processes.get(key)
                    code = proc.returncode if proc else "?"
                    console.append(f"[{now_str()}] Process ended (exit {code})")
                    finished = True
                    break
                if "PAIRING CODE" in line:
                    console.append(">>> " + line + " <<<")
                    # Extract just the code
                    try:
                        code = line.split(":")[-1].strip()
                        q    = self.stdout_queues.get(key)
                        # store for display update on next tick
                        if not hasattr(self, "_pending_pair_code"):
                            self._pending_pair_code = {}
                        self._pending_pair_code[key] = code
                    except Exception:
                        pass
                elif "Send to user" in line:
                    console.append(">>> " + line + " <<<")
                    try:
                        cmd = line.split(":")[-1].strip()
                        # Update the highlighted box
                        if hasattr(self, "_pending_pair_code") and key in self._pending_pair_code:
                            code = self._pending_pair_code.pop(key)
                            if hasattr(self, "pair_code_var"):
                                self.pair_code_var.set(code)
                            if hasattr(self, "pair_cmd_var"):
                                self.pair_cmd_var.set(f"/pair {code}")
                    except Exception:
                        pass
                else:
                    console.append(line)
                    # Intercept pairing code lines for the display box
                    if "[PAIR CODE]:" in line:
                        try:
                            code = line.split("[PAIR CODE]:")[-1].strip()
                            if hasattr(self, "pair_code_var"):
                                self.pair_code_var.set(code)
                        except Exception:
                            pass
                    elif "Send to user:" in line:
                        try:
                            cmd = line.split("Send to user:")[-1].strip()
                            if hasattr(self, "pair_cmd_var"):
                                self.pair_cmd_var.set(cmd)
                        except Exception:
                            pass
        except Queue.Empty:
            pass

        if not finished:
            proc = self.processes.get(key)
            if proc and proc.poll() is None:
                self.root.after(100, lambda: self._poll_output(key, console))
            else:
                # One final drain
                self.root.after(300, lambda: self._poll_output(key, console))

    def _is_running(self, key):
        proc = self.processes.get(key)
        return proc is not None and proc.poll() is None

    # ══════════════════════════════════════════════════════════════════
    #  TOPBAR
    # ══════════════════════════════════════════════════════════════════

    def build_topbar(self):
        top = tk.Frame(self.root, bg=TOPBAR, height=72)
        top.grid(row=0, column=0, sticky="nsew")
        top.grid_columnconfigure(0, weight=1)

        left = tk.Frame(top, bg=TOPBAR)
        left.pack(side="left", padx=18, pady=12)
        self.title_label = tk.Label(left, text="DETECT", bg=TOPBAR, fg=TEXT,
                                    font=("Segoe UI", 24, "bold"))
        self.title_label.pack(anchor="w")
        self.subtitle_label = tk.Label(left, text="Python RTSP Camera Stream",
                                       bg=TOPBAR, fg="#a9bdd5", font=("Segoe UI", 9))
        self.subtitle_label.pack(anchor="w")

        right = tk.Frame(top, bg=TOPBAR)
        right.pack(side="right", padx=12, pady=12)
        nav = tk.Frame(right, bg=TOPBAR)
        nav.pack(side="right", padx=10)

        def top_tab(label, scene):
            return tk.Button(
                nav, text=label, command=lambda s=scene: self.apply_scene(s),
                bg="#13233a", fg=TEXT, activebackground="#1b3557", activeforeground=TEXT,
                relief="flat", bd=0, padx=14, pady=6,
                font=("Segoe UI", 9, "bold"), cursor="hand2",
            )

        for name, label in [("detect", "Detect"), ("enroll", "Enroll"),
                             ("manage", "Manage DB"), ("telegram", "Telegram")]:
            self.tab_buttons[name] = top_tab(label, name)
            self.tab_buttons[name].pack(side="left", padx=5)

    # ══════════════════════════════════════════════════════════════════
    #  BODY / SCENES
    # ══════════════════════════════════════════════════════════════════

    def build_body(self):
        body = tk.Frame(self.root, bg=BG)
        body.grid(row=1, column=0, sticky="nsew")
        main = tk.Frame(body, bg=BG)
        main.pack(fill="both", expand=True, padx=14, pady=14)
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=0)
        main.grid_rowconfigure(0, weight=1)

        self.scene_container = tk.Frame(main, bg=BG)
        self.scene_container.grid(row=0, column=0, sticky="nsew")
        self.scene_container.grid_rowconfigure(0, weight=1)
        self.scene_container.grid_columnconfigure(0, weight=1)

        self.right_rail = tk.Frame(main, bg=BG, width=320)
        self.right_rail.grid(row=0, column=1, sticky="ns", padx=(14, 0))
        self.right_rail.grid_propagate(False)

        self.build_detect_scene()
        self.build_enroll_scene()
        self.build_manage_scene()
        self.build_telegram_scene()

    def apply_scene(self, scene):
        self.active_scene = scene
        for frame in self.scenes.values():
            frame.place_forget()
        self.scenes[scene].place(relx=0, rely=0, relwidth=1, relheight=1)

        self.title_label.config(text={
            "detect": "DETECT", "manage": "MANAGE_DB",
            "enroll": "ENROLL", "telegram": "TELEGRAM",
        }[scene])
        self.subtitle_label.config(text={
            "detect":   "combined.py — RTSP stream + AI detection",
            "manage":   "database.npy — enroll & delete people",
            "enroll":   "enroll.py — capture & save face embeddings",
            "telegram": "Bot / folder-watcher / pairing generator",
        }[scene])

        active_colors = {
            "detect": "#123b64", "manage": "#2c2148",
            "enroll": "#153c2b", "telegram": "#43310c",
        }
        for name, btn in self.tab_buttons.items():
            btn.config(
                bg=active_colors[name] if name == scene else "#13233a",
                relief="sunken" if name == scene else "flat",
            )
        self.populate_right_rail(scene)
        if scene == "manage":
            self.refresh_db_view()

    def clear_right_rail(self):
        for w in self.right_rail.winfo_children():
            w.destroy()

    def populate_right_rail(self, scene):
        self.clear_right_rail()
        card = tk.Frame(self.right_rail, bg=PANEL, bd=0, highlightthickness=0)
        card.pack(fill="both", expand=True)
        tk.Label(card, text="CONTROL PANEL", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 12, "bold"), anchor="w").pack(
            fill="x", padx=16, pady=(14, 10))

        if   scene == "detect":   self.build_detect_rail(card)
        elif scene == "enroll":   self.build_enroll_rail(card)
        elif scene == "manage":   self.build_manage_rail(card)
        else:                     self.build_telegram_rail(card)

    # ══════════════════════════════════════════════════════════════════
    #  DETECT  (runs combined.py)
    # ══════════════════════════════════════════════════════════════════

    def build_detect_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["detect"] = frame
        scrollable = make_scrollable_frame(frame)

        # ── placeholder for OpenCV window ─────────────────────────────
        top_card = tk.Frame(scrollable, bg=PANEL)
        top_card.pack(fill="x", pady=(0, 10))

        tk.Label(top_card,
                 text="Live detection window  (combined.py opens a separate OpenCV window)",
                 bg=PANEL, fg="#bfe7ff", font=("Segoe UI", 11, "bold"), anchor="w"
                 ).pack(fill="x", padx=16, pady=(14, 2))

        stream_area = tk.Frame(top_card, bg="#09101f",
                               highlightthickness=1, highlightbackground="#1e4b77")
        stream_area.pack(padx=16, pady=(0, 16))
        stream_area.config(width=1500, height=800)
        stream_area.pack_propagate(False)

        self.detect_video_label = tk.Label(
            stream_area, bg="#0c1728",
            text="SECURITY MONITOR\n\nPress  ▶ Start Stream  to begin",
            fg="#85a6cc", font=("Segoe UI", 14))
        self.detect_video_label.pack(fill="both", expand=True)
        self._detect_video_thread = None    

        self.detect_status_var = tk.StringVar(value="STATUS: Stopped")
        status_strip = tk.Frame(stream_area, bg="#0f1f34")
        status_strip.pack(side="bottom", fill="x")
        tk.Label(status_strip, textvariable=self.detect_status_var,
                 bg="#0f1f34", fg=TEXT, font=("Consolas", 10, "bold"),
                 anchor="w", padx=14, pady=8).pack(fill="x")

        # ── RTSP URL bar ──────────────────────────────────────────────
        url_bar = tk.Frame(scrollable, bg=PANEL2)
        url_bar.pack(fill="x", pady=(0, 10))
        url_bar.grid_columnconfigure(1, weight=1)
        tk.Label(url_bar, text="RTSP URL", bg=PANEL2, fg="#c8dbf2",
                 font=("Segoe UI", 10, "bold"), width=14
                 ).grid(row=0, column=0, sticky="w", padx=14, pady=12)
        self.detect_rtsp_entry = tk.Entry(
            url_bar, bg="#0a1220", fg=TEXT, insertbackground=TEXT,
            relief="flat", font=("Consolas", 10))
        self.detect_rtsp_entry.insert(
            0, "rtsp://admin:admin@192.168.1.3:554/avstream/channel=1/stream=0.sdp")
        self.detect_rtsp_entry.grid(
            row=0, column=1, sticky="ew", padx=(0, 14), pady=12, ipady=8)

        # ── console ───────────────────────────────────────────────────
        console_card = tk.Frame(scrollable, bg=PANEL)
        console_card.pack(fill="x")
        self.detect_console = ConsolePanel(
            console_card, "Detect terminal  •  combined.py stdout",
            height=22, show_entry=False)
        self.detect_console.pack(fill="both", expand=True)
        self.detect_console.append(
            "Ready — click 'Start Stream' in the control panel.")

    def build_detect_rail(self, parent):
        tk.Label(parent, text="Camera", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w"
                 ).pack(fill="x", padx=16, pady=(0, 4))

        self.detect_camera = tk.StringVar(value="RTSP Camera")
        cam_box = tk.Frame(parent, bg=CARD)
        cam_box.pack(fill="x", padx=14, pady=4)
        tk.Label(cam_box, text="Camera ▾", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
        ttk.Combobox(cam_box, textvariable=self.detect_camera,
                     values=["RTSP Camera", "Laptop Webcam"],
                     state="readonly", width=24).pack(
            fill="x", padx=12, pady=(0, 12))

        style_button(parent, "▶  Start Stream", self.detect_start,
                     "#1e7b4b", width=24).pack(padx=14, pady=(10, 6))
        style_button(parent, "■  Stop Stream",  self.detect_stop,
                     "#a63b46", width=24).pack(padx=14, pady=6)

        self._detect_run_lbl = tk.Label(
            parent, text="● Stopped", bg=PANEL, fg="#a63b46",
            font=("Segoe UI", 10, "bold"))
        self._detect_run_lbl.pack(anchor="w", padx=16, pady=(8, 0))

        tk.Label(parent,
                 text="\ncombined.py opens its own\nOpenCV window for the video.\n"
                      "stdout is streamed here so\nyou see FPS / alert logs.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left"
                 ).pack(anchor="w", padx=16, pady=(8, 0))
        
    def _start_video_preview(self, key, rtsp_url, cam_choice, label):
        """Starts FrameFileReader — reads processed frames written by the subprocess."""
        if not HAS_PIL:
            label.config(
                text="Install Pillow:\n  pip install Pillow",
                fg="#febc2e", font=("Segoe UI", 11))
            return
        frame_path = _DETECT_FRAME_PATH if key == "detect" else _ENROLL_FRAME_PATH
        vt = FrameFileReader(label, frame_path)
        vt.start()
        if key == "detect":
            self._detect_video_thread = vt
        else:
            self._enroll_video_thread = vt


    def detect_start(self):
        if self._is_running("detect"):
            self.detect_console.append(f"[{now_str()}] Already running.")
            return
        cam    = self.detect_camera.get()
        choice = "1" if cam == "RTSP Camera" else "2"
        self.detect_console.clear()
        self.detect_console.append(f"[{now_str()}] Launching combined.py  ({cam}) ...")
        self.detect_status_var.set("STATUS: Starting…")
        ok = self._start_process("detect", SCRIPT_DETECT,
                         self.detect_console, auto_input=choice, headless=True)
        if ok and hasattr(self, "_detect_run_lbl"):
            self._detect_run_lbl.config(text="● Running", fg="#28c840")
            self.detect_status_var.set("STATUS: Running")
        if ok:
            self._start_video_preview(
                "detect",
                self.detect_rtsp_entry.get().strip(),
                self.detect_camera.get(),
                self.detect_video_label,
            )

    def detect_stop(self):
        self._stop_process("detect")
        self.detect_console.append(f"[{now_str()}] Stream stopped.")
        self.detect_status_var.set("STATUS: Stopped")
        if hasattr(self, "_detect_run_lbl"):
            self._detect_run_lbl.config(text="● Stopped", fg="#a63b46")
        if self._detect_video_thread:
            self._detect_video_thread.stop()
            self._detect_video_thread = None

    # ══════════════════════════════════════════════════════════════════
    #  ENROLL  (runs enroll.py)
    # ══════════════════════════════════════════════════════════════════

    def build_enroll_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["enroll"] = frame
        scrollable = make_scrollable_frame(frame)

        top_card = tk.Frame(scrollable, bg=PANEL)
        top_card.pack(fill="x", pady=(0, 10))
        tk.Label(top_card,
                 text="Enrollment window  (enroll.py opens a separate OpenCV window)",
                 bg=PANEL, fg="#bfe7ff", font=("Segoe UI", 11, "bold"), anchor="w"
                 ).pack(fill="x", padx=16, pady=(14, 2))

        stream_area = tk.Frame(top_card, bg="#09101f",
                               highlightthickness=1, highlightbackground="#1e4b77")
        stream_area.pack(padx=16, pady=(0, 16))
        stream_area.config(width=1500, height=800)
        stream_area.pack_propagate(False)

        self.enroll_video_label = tk.Label(
            stream_area, bg="#0c1728",
            text="ENROLLMENT WORKSPACE\n\nPress  ▶ Start Enrollment  to begin",
            fg="#85a6cc", font=("Segoe UI", 14))
        self.enroll_video_label.pack(fill="both", expand=True)
        self._enroll_video_thread = None

        # ── RTSP URL bar ──────────────────────────────────────────────
        bar = tk.Frame(scrollable, bg=PANEL2)
        bar.pack(fill="x", pady=(0, 10))
        bar.grid_columnconfigure(1, weight=1)
        tk.Label(bar, text="RTSP URL", bg=PANEL2, fg="#d2ffe5",
                 font=("Segoe UI", 10, "bold"), width=18
                 ).grid(row=0, column=0, sticky="w", padx=14, pady=12)
        self.enroll_rtsp_entry = tk.Entry(
            bar, bg="#0a1220", fg=TEXT, insertbackground=TEXT, relief="flat")
        self.enroll_rtsp_entry.insert(
            0, "rtsp://admin:admin@192.168.1.3:554/avstream/channel=1/stream=0.sdp")
        self.enroll_rtsp_entry.grid(
            row=0, column=1, sticky="ew", padx=(0, 14), pady=12, ipady=8)

        # ── console ───────────────────────────────────────────────────
        console_card = tk.Frame(scrollable, bg=PANEL)
        console_card.pack(fill="x")
        self.enroll_console = ConsolePanel(
            console_card, "Enroll terminal  •  enroll.py stdout",
            height=22, show_entry=False)
        self.enroll_console.pack(fill="both", expand=True)
        self.enroll_console.append("Ready — click 'Start Enrollment' in the control panel.")

    def build_enroll_rail(self, parent):
        
        self.enroll_camera = tk.StringVar(value="RTSP Camera")
        cam_box = tk.Frame(parent, bg=CARD)
        cam_box.pack(fill="x", padx=14, pady=4)
        tk.Label(cam_box, text="Camera ▾", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
        ttk.Combobox(cam_box, textvariable=self.enroll_camera,
                     values=["RTSP Camera", "Laptop Webcam"],
                     state="readonly", width=24).pack(
            fill="x", padx=12, pady=(0, 12))

        style_button(parent, "▶  Start Enrollment", self.enroll_start,
                     "#1f7a4b", width=24).pack(padx=14, pady=(10, 6))
        style_button(parent, "■  Stop Enrollment",  self.enroll_stop,
                     "#a63b46", width=24).pack(padx=14, pady=6)

        self._enroll_run_lbl = tk.Label(
            parent, text="● Stopped", bg=PANEL, fg="#a63b46",
            font=("Segoe UI", 10, "bold"))
        self._enroll_run_lbl.pack(anchor="w", padx=16, pady=(8, 4))

        # ── keyboard reference ─────────────────────────────────────────
        sep = tk.Frame(parent, bg=PANEL2, height=1)
        sep.pack(fill="x", padx=14, pady=10)
        
        for key, desc in [("C",     "Capture face"),
                           ("Enter", "Save (type name first)"),
                           ("Esc",   "Cancel capture"),
                           ("Q",     "Quit enrollment")]:
            row = tk.Frame(parent, bg=CARD)
            row.pack(fill="x", padx=14, pady=2)
            tk.Label(row, text=f"  [{key}]", bg=CARD, fg="#febc2e",
                     font=("Consolas", 10, "bold"), width=9).pack(side="left", pady=6)
            tk.Label(row, text=desc, bg=CARD, fg=TEXT,
                     font=("Segoe UI", 9)).pack(side="left", pady=6)
        
        sep2 = tk.Frame(parent, bg=PANEL2, height=1)
        sep2.pack(fill="x", padx=14, pady=8)
        tk.Label(parent, text="Send command to enroll.py:",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")
                 ).pack(anchor="w", padx=16, pady=(0, 4))

        style_button(parent, "[C]  Capture face",
                     lambda: self._send_stdin("enroll", "CAPTURE"),
                     "#1f6b3a", width=24).pack(padx=14, pady=3)
        style_button(parent, "[Esc]  Cancel",
                     lambda: self._send_stdin("enroll", "CANCEL"),
                     "#9d6323", width=24).pack(padx=14, pady=3)

        name_box = tk.Frame(parent, bg=CARD)
        name_box.pack(fill="x", padx=14, pady=4)
        tk.Label(name_box, text="Name to save:", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w", padx=10, pady=(6, 2))
        self._enroll_name_var = tk.StringVar()
        tk.Entry(name_box, textvariable=self._enroll_name_var,
                 bg="#0a1220", fg=TEXT, insertbackground=TEXT,
                 relief="flat", font=("Consolas", 10)
                 ).pack(fill="x", padx=10, pady=(0, 8), ipady=6)

        def _do_save():
            name = self._enroll_name_var.get().strip()
            if not name:
                return
            self._send_stdin("enroll", f"SAVE:{name}")
        style_button(parent, "[Enter]  Save name",
                     _do_save, "#1d6991", width=24).pack(padx=14, pady=3)

        tk.Label(parent,
                 text="\nAfter stopping, the DB is\nauto-refreshed in Manage DB.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left"
                 ).pack(anchor="w", padx=16, pady=(10, 0))

    def enroll_start(self):
        if self._is_running("enroll"):
            self.enroll_console.append(f"[{now_str()}] Already running.")
            return
        cam    = self.enroll_camera.get()
        choice = "1" if cam == "RTSP Camera" else "2"
        self.enroll_console.clear()
        self.enroll_console.append(f"[{now_str()}] Launching enroll.py  ({cam}) ...")
        ok = self._start_process("enroll", SCRIPT_ENROLL,
                         self.enroll_console, auto_input=choice, headless=True)
        if ok and hasattr(self, "_enroll_run_lbl"):
            self._enroll_run_lbl.config(text="● Running", fg="#28c840")
        if ok:
            self._start_video_preview(
                "enroll",
                self.enroll_rtsp_entry.get().strip(),
                self.enroll_camera.get(),
                self.enroll_video_label,
            )

    def enroll_stop(self):
        self._stop_process("enroll")
        self.enroll_console.append(f"[{now_str()}] Enrollment stopped.")
        if hasattr(self, "_enroll_run_lbl"):
            self._enroll_run_lbl.config(text="● Stopped", fg="#a63b46")
        # Refresh DB view since user may have enrolled someone
        self.refresh_db_view()
        self.enroll_console.append(
            f"[{now_str()}] DB refreshed — check Manage DB tab.")
        if self._enroll_video_thread:
            self._enroll_video_thread.stop()
            self._enroll_video_thread = None

    # ══════════════════════════════════════════════════════════════════
    #  MANAGE DB  (reads / writes database.npy directly — no subprocess)
    # ══════════════════════════════════════════════════════════════════

    def build_manage_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["manage"] = frame
        scrollable = make_scrollable_frame(frame)

        preview_shell = tk.Frame(scrollable, bg=PANEL)
        preview_shell.pack(fill="both", expand=True, padx=14, pady=14)

        tk.Label(preview_shell, text="Database preview  —  database.npy",
                 bg=PANEL, fg="#bfb1ff",
                 font=("Segoe UI", 12, "bold"), anchor="w"
                 ).pack(fill="x", padx=16, pady=(14, 2))
        tk.Label(preview_shell,
                 text="Changes take effect immediately and are written to disk.",
                 bg=PANEL, fg="#7f95b6", font=("Segoe UI", 9), anchor="w"
                 ).pack(fill="x", padx=16, pady=(0, 10))

        preview_surface = tk.Frame(preview_shell, bg="#09101f",
                                   highlightthickness=1,
                                   highlightbackground="#2a3c57")
        preview_surface.pack(padx=16, pady=(0, 16))
        preview_surface.config(width=1500, height=380)
        preview_surface.pack_propagate(False)

        wrap = tk.Frame(preview_surface, bg="#09101f")
        wrap.pack(fill="both", expand=True, padx=10, pady=10)
        self.db_scroll = tk.Scrollbar(wrap, orient="vertical")
        self.db_scroll.pack(side="right", fill="y")
        self.db_text = ReadOnlyText(
            wrap, bg="#09101f", fg=TEXT, relief="flat", bd=0,
            font=("Consolas", 11), wrap="word", padx=10, pady=10,
            yscrollcommand=self.db_scroll.set,
        )
        self.db_text.pack(side="left", fill="both", expand=True)
        self.db_scroll.config(command=self.db_text.yview)

        bottom = tk.Frame(preview_shell, bg="#101a2d")
        bottom.pack(fill="x", padx=16, pady=(0, 16))
        self.manage_hint = tk.Label(
            bottom, text="Total people enrolled: —",
            bg="#101a2d", fg="#cdd9ff",
            font=("Segoe UI", 9, "bold"), anchor="w", padx=12, pady=8)
        self.manage_hint.pack(fill="x")

        # ── console ───────────────────────────────────────────────────
        console_card = tk.Frame(scrollable, bg=PANEL)
        console_card.pack(fill="x", padx=14, pady=(0, 14))
        self.manage_console = ConsolePanel(
            console_card, "Manage DB log",
            height=16, show_entry=False)
        self.manage_console.pack(fill="both", expand=True)
        self.manage_console.append(
            "DB manager ready — use the buttons in the control panel →")

    # ── db helpers ────────────────────────────────────────────────────
    def _load_db(self):
        if not HAS_NUMPY:
            return None, "numpy not installed"
        if not os.path.exists(DB_PATH):
            return [], f"database.npy not found at:\n  {DB_PATH}"
        try:
            return list(np.load(DB_PATH, allow_pickle=True)), None
        except Exception as e:
            return None, str(e)

    def _save_db(self, db):
        if not HAS_NUMPY:
            return False, "numpy not installed"
        try:
            np.save(DB_PATH, db)
            return True, None
        except Exception as e:
            return False, str(e)

    def refresh_db_view(self):
        db, err = self._load_db()
        self.db_text.delete("1.0", "end")
        if err and db is None:
            self.db_text.insert("end", f"ERROR: {err}\n")
            self.manage_hint.config(text="Error loading database")
            return

        lines = [
            "==============================",
            "       DATABASE MANAGER",
            "==============================",
            f"Total people enrolled: {len(db)}",
            "------------------------------",
        ]
        if db:
            for i, p in enumerate(db):
                n_photos = len(p.get("embeddings", [p.get("embedding")]))
                lines.append(f"  {i+1}. {p['name']}  ({n_photos} photo(s))")
        else:
            lines.append("  (database is empty)")
        lines += [
            "------------------------------",
            "  Use the buttons → to manage",
            "==============================",
        ]
        self.db_text.insert("end", "\n".join(lines) + "\n")
        self.manage_hint.config(text=f"Total people enrolled: {len(db)}")

    def build_manage_rail(self, parent):
        tk.Label(parent, text="Database actions", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w"
                 ).pack(fill="x", padx=16, pady=(0, 8))

        style_button(parent, "Delete person",  self.manage_delete,
                     "#9a3750", width=24).pack(padx=14, pady=6)
        style_button(parent, "Clear database", self.manage_clear,
                     "#9d6b23", width=24).pack(padx=14, pady=6)
        style_button(parent, "Refresh list",   self.manage_refresh,
                     "#175f8e", width=24).pack(padx=14, pady=6)

        sep = tk.Frame(parent, bg=PANEL2, height=1)
        sep.pack(fill="x", padx=14, pady=10)

        tk.Label(parent, text="Quick command  (D / C / R):",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9)
                 ).pack(anchor="w", padx=16, pady=(0, 4))
        cmd_box = tk.Frame(parent, bg=CARD)
        cmd_box.pack(fill="x", padx=14, pady=4)
        self.manage_entry = tk.Entry(
            cmd_box, bg="#0a1220", fg=TEXT, insertbackground=TEXT, relief="flat")
        self.manage_entry.insert(0, "D")
        self.manage_entry.pack(fill="x", padx=12, pady=10, ipady=8)
        self.manage_entry.bind("<Return>", lambda e: self.manage_enter())
        style_button(parent, "Enter", self.manage_enter,
                     "#1d6991", width=24).pack(padx=14, pady=(4, 8))

        tk.Label(parent,
                 text="This panel reads & writes\ndatabase.npy directly.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left"
                 ).pack(anchor="w", padx=16, pady=(10, 0))

    def manage_delete(self):
        db, err = self._load_db()
        if db is None:
            self.manage_console.append(f"[ERROR] {err}")
            return
        if not db:
            self.manage_console.append("Database is empty — nothing to delete.")
            return

        items = [f"{i+1}. {p['name']}" for i, p in enumerate(db)]
        idx   = self._pick_dialog("Delete Person",
                                  "Select the person to remove:", items)
        if idx is None:
            self.manage_console.append("Delete cancelled.")
            return

        name = db[idx]["name"]
        confirm = messagebox.askyesno(
            "Confirm", f"Permanently delete '{name}' and all their photos?")
        if confirm:
            db.pop(idx)
            ok, err2 = self._save_db(db)
            if ok:
                self.manage_console.append(
                    f"[{now_str()}] '{name}' deleted from database.")
                self.refresh_db_view()
            else:
                self.manage_console.append(f"[ERROR] Save failed: {err2}")
        else:
            self.manage_console.append("Delete cancelled.")

    def manage_clear(self):
        confirm = messagebox.askyesno(
            "Clear Database",
            "Delete ALL persons?\nThis cannot be undone.")
        if confirm:
            ok, err = self._save_db([])
            if ok:
                self.manage_console.append(
                    f"[{now_str()}] Database cleared.")
                self.refresh_db_view()
            else:
                self.manage_console.append(f"[ERROR] Save failed: {err}")
        else:
            self.manage_console.append("Clear cancelled.")

    def manage_refresh(self):
        self.refresh_db_view()
        self.manage_console.append(f"[{now_str()}] List refreshed.")

    def manage_enter(self):
        cmd = self.manage_entry.get().strip().upper()
        if cmd == "D":
            self.manage_delete()
        elif cmd == "C":
            self.manage_clear()
        elif cmd == "R":
            self.manage_refresh()
        else:
            self.manage_console.append(
                f"Unknown command '{cmd}'. Use D (delete), C (clear), R (refresh).")

    def _pick_dialog(self, title, prompt, items):
        """Popup listbox — returns selected index or None."""
        result = [None]
        dlg = tk.Toplevel(self.root)
        dlg.title(title)
        dlg.configure(bg=BG)
        dlg.geometry("420x320")
        dlg.grab_set()
        dlg.resizable(False, False)

        tk.Label(dlg, text=prompt, bg=BG, fg=TEXT,
                 font=("Segoe UI", 10)).pack(pady=(14, 6))

        lb = tk.Listbox(dlg, bg=CARD, fg=TEXT, selectbackground="#1d6991",
                        font=("Consolas", 11), relief="flat", bd=0)
        lb.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        for item in items:
            lb.insert("end", item)
        lb.selection_set(0)

        def on_ok():
            sel = lb.curselection()
            if sel:
                result[0] = sel[0]
            dlg.destroy()

        btns = tk.Frame(dlg, bg=BG)
        btns.pack(pady=(0, 14))
        tk.Button(btns, text="  Delete  ", command=on_ok,
                  bg="#9a3750", fg=TEXT, relief="flat", padx=16, pady=8,
                  font=("Segoe UI", 10, "bold"), cursor="hand2"
                  ).pack(side="left", padx=8)
        tk.Button(btns, text="  Cancel  ", command=dlg.destroy,
                  bg="#2c3e57", fg=TEXT, relief="flat", padx=16, pady=8,
                  font=("Segoe UI", 10, "bold"), cursor="hand2"
                  ).pack(side="left", padx=8)

        dlg.wait_window()
        return result[0]

    # ══════════════════════════════════════════════════════════════════
    #  TELEGRAM  (3 subprocesses)
    # ══════════════════════════════════════════════════════════════════

    def build_telegram_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["telegram"] = frame
        scrollable = make_scrollable_frame(frame)

        grid = tk.Frame(scrollable, bg=BG)
        grid.pack(fill="both", expand=True)
        grid.update_idletasks()                      # force geometry resolution
        grid.grid_rowconfigure(0, weight=1, minsize=680)
        grid.grid_columnconfigure(0, weight=3)
        grid.grid_columnconfigure(1, weight=2)
        grid.grid_rowconfigure(0, weight=1)

        # ── left: 3 terminals ─────────────────────────────────────────
        left_col = tk.Frame(grid, bg=BG)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left_col.grid_rowconfigure(0, weight=1)
        left_col.grid_rowconfigure(1, weight=1)
        left_col.grid_rowconfigure(2, weight=1)
        left_col.grid_columnconfigure(0, weight=1)

        self.tele1 = ConsolePanel(
            left_col, "Terminal 1  •  telegram_bot.py",
            ["Bot not started."], height=18, show_entry=False)
        self.tele1.grid(row=0, column=0, sticky="nsew", pady=(0, 8))

        self.tele2 = ConsolePanel(
            left_col, "Terminal 2  •  folder_watcher.py",
            ["Watcher not started."], height=18, show_entry=False)
        self.tele2.grid(row=1, column=0, sticky="nsew", pady=8)

        self.tele3 = ConsolePanel(
            left_col, "Terminal 3  •  pairing_generator.py",
            ["Pairing generator not started."], height=18, show_entry=False)
        self.tele3.grid(row=2, column=0, sticky="nsew", pady=(8, 0))

        # ── right: status ─────────────────────────────────────────────
        right_col = tk.Frame(grid, bg=PANEL)
        right_col.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        tk.Label(right_col, text="Telegram System Status",
                 bg=PANEL, fg="#f0c040",
                 font=("Segoe UI", 12, "bold"), anchor="w"
                 ).pack(fill="x", padx=16, pady=(16, 12))

        for label, attr in [("Bot",     "tele_bot_status"),
                             ("Watcher", "tele_watch_status"),
                             ("Pairing", "tele_pair_status")]:
            row = tk.Frame(right_col, bg=CARD)
            row.pack(fill="x", padx=14, pady=4)
            tk.Label(row, text=f"  {label}", bg=CARD, fg=TEXT,
                     font=("Segoe UI", 10, "bold"), width=10
                     ).pack(side="left", pady=10, padx=4)
            sl = tk.Label(row, text="● Stopped", bg=CARD, fg="#a63b46",
                          font=("Segoe UI", 10))
            sl.pack(side="left", pady=10)
            self.tele_status_labels[attr] = sl

        sep = tk.Frame(right_col, bg=PANEL2, height=1)
        sep.pack(fill="x", padx=14, pady=10)

        # ── Pairing code display box ──────────────────────────────────
        tk.Label(right_col, text="LATEST PAIRING CODE",
                 bg=PANEL, fg="#f0c040",
                 font=("Segoe UI", 9, "bold"), anchor="w"
                 ).pack(fill="x", padx=16, pady=(0, 4))

        pair_box = tk.Frame(right_col, bg="#1a0a00",
                            highlightthickness=2,
                            highlightbackground="#f0c040")
        pair_box.pack(fill="x", padx=14, pady=(0, 10))

        self.pair_code_var = tk.StringVar(value="—  not generated yet  —")
        self.pair_code_lbl = tk.Label(
            pair_box,
            textvariable=self.pair_code_var,
            bg="#1a0a00", fg="#ffe066",
            font=("Consolas", 18, "bold"),
            anchor="center", pady=16)
        self.pair_code_lbl.pack(fill="x")

        self.pair_cmd_var = tk.StringVar(value="")
        tk.Label(pair_box,
                 textvariable=self.pair_cmd_var,
                 bg="#1a0a00", fg="#aaaaaa",
                 font=("Consolas", 10),
                 anchor="center", pady=(0)).pack(fill="x", pady=(0, 10))

        tk.Label(right_col, text="Script file status:",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold"), anchor="w"
                 ).pack(fill="x", padx=16, pady=(0, 4))

        for label, path in [("Bot:",     SCRIPT_TELE_BOT),
                             ("Watcher:", SCRIPT_TELE_WAT),
                             ("Pairing:", SCRIPT_TELE_GEN)]:
            exists = os.path.exists(path)
            row    = tk.Frame(right_col, bg=PANEL)
            row.pack(fill="x", padx=14, pady=1)
            tk.Label(row, text=f"  {label}", bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8, "bold"), width=10).pack(side="left")
            tk.Label(row,
                     text=os.path.basename(path) + ("  ✓" if exists else "  ✗ (not found)"),
                     bg=PANEL, fg=TEXT if exists else "#ff6b6b",
                     font=("Consolas", 8)).pack(side="left")

        tk.Label(right_col,
                 text="\ntelegram_bot.py and\nfolder_watcher.py run until\nyou click Stop.\n\n"
                      "pairing_generator.py runs once\nand exits automatically after\n"
                      "printing the pairing code.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left"
                 ).pack(anchor="w", padx=16, pady=(12, 0))

    def build_telegram_rail(self, parent):
        tk.Label(parent, text="Start individual", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w"
                 ).pack(fill="x", padx=16, pady=(0, 4))

        style_button(parent, "▶  Start Bot",      self._tele_start_bot,
                     "#9c6a20", width=24).pack(padx=14, pady=4)
        style_button(parent, "▶  Start Watcher",  self._tele_start_watch,
                     "#1f7a4b", width=24).pack(padx=14, pady=4)
        style_button(parent, "▶  Gen Pair Code",  self._tele_gen_pair,
                     "#1d6991", width=24).pack(padx=14, pady=4)

        sep = tk.Frame(parent, bg=PANEL2, height=1)
        sep.pack(fill="x", padx=14, pady=10)

        style_button(parent, "▶  Start All",  self.telegram_start_all,
                     "#7a4f20", width=24).pack(padx=14, pady=4)
        style_button(parent, "■  Stop All",   self.telegram_stop_all,
                     "#a63b46", width=24).pack(padx=14, pady=4)

        sep2 = tk.Frame(parent, bg=PANEL2, height=1)
        sep2.pack(fill="x", padx=14, pady=10)

        tk.Label(parent, text="Stop individual", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w"
                 ).pack(fill="x", padx=16, pady=(0, 4))
        style_button(parent, "■  Stop Bot",     self._tele_stop_bot,
                     "#723040", width=24).pack(padx=14, pady=4)
        style_button(parent, "■  Stop Watcher", self._tele_stop_watch,
                     "#723040", width=24).pack(padx=14, pady=4)

        tk.Label(parent,
                 text="\nAll scripts must be in the\nsame folder as main.py.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left"
                 ).pack(anchor="w", padx=16, pady=(10, 0))

    # ── telegram helpers ──────────────────────────────────────────────
    def _tele_set_status(self, attr, running):
        lbl = self.tele_status_labels.get(attr)
        if lbl:
            lbl.config(
                text="● Running" if running else "● Stopped",
                fg="#28c840" if running else "#a63b46",
            )

    def _tele_start_bot(self):
        if self._is_running("tele_bot"):
            self.tele1.append(f"[{now_str()}] Bot already running."); return
        self.tele1.append(f"[{now_str()}] Starting telegram_bot.py ...")
        ok = self._start_process("tele_bot", SCRIPT_TELE_BOT, self.tele1)
        if ok:
            self._tele_set_status("tele_bot_status", True)

    def _tele_start_watch(self):
        if self._is_running("tele_watch"):
            self.tele2.append(f"[{now_str()}] Watcher already running."); return
        self.tele2.append(f"[{now_str()}] Starting folder_watcher.py ...")
        ok = self._start_process("tele_watch", SCRIPT_TELE_WAT, self.tele2)
        if ok:
            self._tele_set_status("tele_watch_status", True)

    def _tele_gen_pair(self):
        self.tele3.append(f"[{now_str()}] Generating pairing code ...")
        if hasattr(self, "pair_code_var"):
            self.pair_code_var.set("generating...")
            self.pair_cmd_var.set("")
        ok = self._start_process("tele_pair", SCRIPT_TELE_GEN, self.tele3)
        if ok:
            self._tele_set_status("tele_pair_status", True)

    def _tele_stop_bot(self):
        self._stop_process("tele_bot")
        self.tele1.append(f"[{now_str()}] Bot stopped.")
        self._tele_set_status("tele_bot_status", False)

    def _tele_stop_watch(self):
        self._stop_process("tele_watch")
        self.tele2.append(f"[{now_str()}] Watcher stopped.")
        self._tele_set_status("tele_watch_status", False)

    def telegram_start_all(self):
        self._tele_start_bot()
        self._tele_start_watch()
        self._tele_gen_pair()

    def telegram_stop_all(self):
        self._tele_stop_bot()
        self._tele_stop_watch()
        self._stop_process("tele_pair")
        self.tele3.append(f"[{now_str()}] Pairing generator stopped.")
        self._tele_set_status("tele_pair_status", False)


# ══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    root = tk.Tk()
    app  = DashboardApp(root)
    root.mainloop()