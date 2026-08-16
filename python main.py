import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
import random

BG = "#07111f"
TOPBAR = "#0c1628"
PANEL = "#0d1b2f"
PANEL2 = "#10233d"
CARD = "#132845"
TEXT = "#ecf4ff"
MUTED = "#93a7c3"

def now_str():
    return datetime.now().strftime("%H:%M:%S")

def style_button(master, text, command, bg, fg=TEXT, width=16):
    return tk.Button(
        master,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=bg,
        activeforeground=fg,
        relief="flat",
        bd=0,
        padx=12,
        pady=10,
        font=("Segoe UI", 10, "bold"),
        cursor="hand2",
        width=width,
    )

def make_scrollable_frame(parent, bg=BG):
    container = tk.Frame(parent, bg=bg)
    container.pack(fill="both", expand=True)

    canvas = tk.Canvas(container, bg=bg, highlightthickness=0)
    scrollbar = tk.Scrollbar(container, orient="vertical", command=canvas.yview)
    scrollable = tk.Frame(canvas, bg=bg)

    scrollable.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )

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
    def __init__(self, master, title, initial_lines=None, height=12, width=100, show_entry=True):
        super().__init__(master, bg=PANEL)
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
        

        body = tk.Frame(self, bg="#09101f")
        body.pack(fill="both", expand=True, padx=1, pady=(1, 0))

        text_wrap = tk.Frame(body, bg="#09101f")
        text_wrap.pack(fill="both", expand=True)

        self.scrollbar = tk.Scrollbar(text_wrap, orient="vertical")
        self.scrollbar.pack(side="right", fill="y")

        self.output = ReadOnlyText(
            text_wrap,
            height=height,
            width=width,
            bg="#09101f",
            fg="#dce8f7",
            insertbackground=TEXT,
            relief="flat",
            bd=0,
            font=("Consolas", 10),
            padx=12,
            pady=10,
            wrap="word",
            yscrollcommand=self.scrollbar.set,
        )
        self.output.pack(side="left", fill="both", expand=True)
        self.scrollbar.config(command=self.output.yview)

        self.entry = None
        self.send_btn = None

        if show_entry:
            entry_bar = tk.Frame(self, bg=PANEL)
            entry_bar.pack(fill="x", padx=1, pady=(0, 1))

            self.entry = tk.Entry(
                entry_bar,
                bg="#0a1220",
                fg=TEXT,
                insertbackground=TEXT,
                relief="flat",
                bd=0,
                font=("Consolas", 10),
            )
            self.entry.pack(side="left", fill="x", expand=True, padx=(0, 8), ipady=8)
            self.entry.bind("<Return>", self._on_enter)

            self.send_btn = tk.Button(
                entry_bar,
                text="Send",
                command=self._on_enter,
                bg="#193554",
                fg=TEXT,
                activebackground="#24486f",
                activeforeground=TEXT,
                relief="flat",
                bd=0,
                padx=16,
                pady=8,
                font=("Segoe UI", 10, "bold"),
                cursor="hand2",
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

    def _on_enter(self, event=None):
        if self.entry is None:
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.append(f"> {text}")
        self.entry.delete(0, "end")

class DashboardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Detect")
        self.root.configure(bg=BG)
        self.root.geometry("1700x1000")
        self.root.minsize(1450, 900)

        self.active_scene = "detect"
        self.tab_buttons = {}
        self.scenes = {}

        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self.build_topbar()
        self.build_body()
        self.apply_scene("detect")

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

        def top_tab(text, scene):
            btn = tk.Button(nav, text=text, command=lambda s=scene: self.apply_scene(s),
                            bg="#13233a", fg=TEXT, activebackground="#1b3557",
                            activeforeground=TEXT, relief="flat", bd=0, padx=14, pady=6,
                            font=("Segoe UI", 9, "bold"), cursor="hand2")
            return btn

        self.tab_buttons["detect"] = top_tab("Detect", "detect")
        self.tab_buttons["enroll"] = top_tab("Enroll", "enroll")
        self.tab_buttons["manage"] = top_tab("Manage DB", "manage")
        self.tab_buttons["telegram"] = top_tab("Telegram", "telegram")

        for btn in self.tab_buttons.values():
            btn.pack(side="left", padx=5)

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
        self.build_manage_scene()
        self.build_enroll_scene()
        self.build_telegram_scene()

    def apply_scene(self, scene):
        self.active_scene = scene
        for frame in self.scenes.values():
            frame.place_forget()
        self.scenes[scene].place(relx=0, rely=0, relwidth=1, relheight=1)

        self.title_label.config(text={
            "detect": "DETECT",
            "manage": "MANAGE_DB",
            "enroll": "ENROLL",
            "telegram": "TELEGRAM",
        }[scene])

        self.subtitle_label.config(text={
            "detect": "Python RTSP Camera Stream",
            "manage": "Database manager",
            "enroll": "Enrollment workspace",
            "telegram": "Telegram control panel",
        }[scene])

        active_colors = {
            "detect": "#123b64",
            "manage": "#2c2148",
            "enroll": "#153c2b",
            "telegram": "#43310c",
        }
        for name, btn in self.tab_buttons.items():
            btn.config(bg=active_colors[name] if name == scene else "#13233a",
                       relief="sunken" if name == scene else "flat")

        self.populate_right_rail(scene)

    def clear_right_rail(self):
        for w in self.right_rail.winfo_children():
            w.destroy()

    def populate_right_rail(self, scene):
        self.clear_right_rail()
        card = tk.Frame(self.right_rail, bg=PANEL, bd=0, highlightthickness=0)
        card.pack(fill="both", expand=True)

        tk.Label(card, text="CONTROL PANEL", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 12, "bold"), anchor="w").pack(fill="x", padx=16, pady=(14, 10))

        if scene == "detect":
            self.build_detect_rail(card)
        elif scene == "manage":
            self.build_manage_rail(card)
        elif scene == "enroll":
            self.build_enroll_rail(card)
        else:
            self.build_telegram_rail(card)

    # ---------- DETECT ----------
    def build_detect_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["detect"] = frame
        scrollable = make_scrollable_frame(frame)

        top_wrap = tk.Frame(scrollable, bg=BG)
        top_wrap.pack(fill="x", pady=(0, 12))

        top_card = tk.Frame(top_wrap, bg=PANEL)
        top_card.pack(fill="both", expand=True)

        tk.Label(top_card, text="Live stream window: RTSP / webcam video will appear here",
                 bg=PANEL, fg="#bfe7ff", font=("Segoe UI", 11, "bold"), anchor="w").pack(
            fill="x", padx=16, pady=(14, 2)
        )

        stream_area = tk.Frame(top_card, bg="#09101f", highlightthickness=1, highlightbackground="#1e4b77")
        stream_area.pack(padx=16, pady=(0, 16))
        stream_area.config(width=1500, height=850)
        stream_area.pack_propagate(False)

        top_line = tk.Frame(stream_area, bg="#0c1728")
        top_line.pack(fill="both", expand=True, padx=16, pady=16)

        tk.Label(top_line, text="Python RTSP Camera Stream",
                 bg="#0c1728", fg=TEXT, font=("Segoe UI", 26, "bold")).pack(pady=(90, 30))
        tk.Label(top_line, text="This is the live detection window placeholder",
                 bg="#0c1728", fg="#85a6cc", font=("Segoe UI", 11)).pack(pady=(0, 80))

        status_strip = tk.Frame(stream_area, bg="#0f1f34")
        status_strip.pack(side="bottom", fill="x")
        self.detect_status = tk.Label(status_strip, text="FPS: 0 | PERSONS: 0 | FACES: 0",
                                      bg="#0f1f34", fg=TEXT, font=("Consolas", 10, "bold"),
                                      anchor="w", padx=14, pady=8)
        self.detect_status.pack(fill="x")

        url_bar = tk.Frame(scrollable, bg=PANEL2)
        url_bar.pack(fill="x", pady=(12, 12))
        url_bar.grid_columnconfigure(1, weight=1)

        tk.Label(url_bar, text="RTSP URL", bg=PANEL2, fg="#c8dbf2",
                 font=("Segoe UI", 10, "bold"), width=14).grid(row=0, column=0, sticky="w", padx=14, pady=12)

        self.detect_rtsp_entry = tk.Entry(url_bar, bg="#0a1220", fg=TEXT, insertbackground=TEXT,
                                          relief="flat", font=("Consolas", 10))
        self.detect_rtsp_entry.insert(0, "rtsp://admin:admin@192.168.1.3:554/avstream/channel=1/stream=0.sdp")
        self.detect_rtsp_entry.grid(row=0, column=1, sticky="ew", padx=(0, 14), pady=12, ipady=8)

        console_card = tk.Frame(scrollable, bg=PANEL)
        console_card.pack(fill="x", pady=(10, 0))

        detect_lines = [
            "==============================",
            "          DETECT MODE",
            "==============================",
            "Loading camera list...",
            "Camera selected: RTSP Camera",
            "Connecting to stream...",
            "RTSP connected successfully.",
            "AI pipeline ready.",
            "FPS: 28 | PERSONS: 2 | FACES: 2",
            "NORMAL: 0 person(s) undetected",
            "==============================",
            "Enter RTSP URL or use camera selector above.",
        ]
        self.detect_console = ConsolePanel(console_card, "Detect terminal", detect_lines, height=25, show_entry=True)
        self.detect_console.pack(fill="both", expand=True)

    def build_detect_rail(self, parent):
        tk.Label(parent, text="Quick actions for Detect", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=16, pady=(0, 10))

        self.detect_camera = tk.StringVar(value="RTSP Camera")

        camera_box = tk.Frame(parent, bg=CARD)
        camera_box.pack(fill="x", padx=14, pady=8)

        tk.Label(camera_box, text="Camera ▾", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 2))

        cam_select = ttk.Combobox(camera_box, textvariable=self.detect_camera,
                                  values=["RTSP Camera", "Laptop Webcam"], state="readonly", width=24)
        cam_select.pack(fill="x", padx=12, pady=(0, 12))

        style_button(parent, "Start Stream", self.detect_start, "#1e7b4b", width=24).pack(padx=14, pady=(12, 8))
        style_button(parent, "Stop Stream", self.detect_stop, "#a63b46", width=24).pack(padx=14, pady=8)

        tk.Label(parent, text="Buttons help new users\nwithout typing syntax.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left").pack(
            anchor="w", padx=16, pady=(18, 6)
        )

    def detect_start(self):
        cam = self.detect_camera.get()
        self.detect_console.append(f"[{now_str()}] Start Stream clicked")
        self.detect_console.append(f"Selected camera: {cam}")
        self.detect_console.append("Connecting to stream...")
        self.detect_console.append("RTSP connected successfully.")
        self.detect_console.append("AI pipeline ready.")
        self.detect_status.config(text="FPS: 28 | PERSONS: 2 | FACES: 2")

    def detect_stop(self):
        self.detect_console.append(f"[{now_str()}] Stop Stream clicked")
        self.detect_console.append("Stream stopped.")
        self.detect_status.config(text="FPS: 0 | PERSONS: 0 | FACES: 0")


    # ---------- ENROLL ----------
    def build_enroll_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["enroll"] = frame
        scrollable = make_scrollable_frame(frame)

        top_split = tk.Frame(scrollable, bg=BG)
        top_split.pack(fill="x", pady=(0, 12))
        top_split.grid_columnconfigure(0, weight=0)
        top_split.grid_columnconfigure(1, weight=0)

        top_wrap = tk.Frame(scrollable, bg=BG)
        top_wrap.pack(fill="x", pady=(0, 12))

        top_card = tk.Frame(top_wrap, bg=PANEL)
        top_card.pack(fill="both", expand=True)

        tk.Label(top_card, text="Live stream window: RTSP / webcam video will appear here",
                 bg=PANEL, fg="#bfe7ff", font=("Segoe UI", 11, "bold"), anchor="w").pack(
            fill="x", padx=16, pady=(14, 2)
        )

        stream_area = tk.Frame(top_card, bg="#09101f", highlightthickness=1, highlightbackground="#1e4b77")
        stream_area.pack(padx=16, pady=(0, 16))
        stream_area.config(width=1500, height=800)
        stream_area.pack_propagate(False)

        top_line = tk.Frame(stream_area, bg="#0c1728")
        top_line.pack(fill="both", expand=True, padx=16, pady=16)

        tk.Label(top_line, text="Python RTSP Camera Stream",
                 bg="#0c1728", fg=TEXT, font=("Segoe UI", 26, "bold")).pack(pady=(90, 30))
        tk.Label(top_line, text="This is the capture window",
                 bg="#0c1728", fg="#85a6cc", font=("Segoe UI", 11)).pack(pady=(0, 80))

        status_strip = tk.Frame(stream_area, bg="#0f1f34")
        status_strip.pack(side="bottom", fill="x")
        self.detect_status.pack(fill="x")

        bar = tk.Frame(scrollable, bg=PANEL2)
        bar.pack(fill="x", pady=(12, 12))
        bar.grid_columnconfigure(1, weight=1)

        tk.Label(bar, text="RTSP URL", bg=PANEL2, fg="#d2ffe5",
                 font=("Segoe UI", 10, "bold"), width=18).grid(row=0, column=0, sticky="w", padx=14, pady=12)

        self.enroll_rtsp_entry = tk.Entry(bar, bg="#0a1220", fg=TEXT, insertbackground=TEXT, relief="flat")
        self.enroll_rtsp_entry.insert(0, "rtsp://admin:admin@192.168.1.3:554/avstream/channel=1/stream=0.sdp")
        self.enroll_rtsp_entry.grid(row=0, column=1, sticky="ew", padx=(0, 14), pady=12, ipady=8)

        console_card = tk.Frame(scrollable, bg=PANEL)
        console_card.pack(fill="x", padx=0, pady=(10, 14))

        enroll_lines = [
            "--- SELECT CAMERA ---",
            "  1 — IP Camera (RTSP)",
            "  2 — Laptop Webcam",
            "---------------------",
            "Enter 1 or 2: 1",
            "Using IP Camera (RTSP)",
            "",
            "Connecting to IP camera...",
            "IP camera connected successfully.",
            "--- ENROLLMENT MODE ---",
            "Press C to capture | Type name on screen | Enter to save | Esc to cancel | Q to quit",
            "-----------------------------------------------------------------------",
        ]
        self.enroll_console = ConsolePanel(console_card, "Enroll terminal", enroll_lines, height=25, show_entry=True)
        self.enroll_console.pack(fill="both", expand=True)

    def build_enroll_rail(self, parent):
        tk.Label(parent, text="Enrollment actions", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=16, pady=(0, 10))

        self.enroll_camera = tk.StringVar(value="RTSP Camera")
        camera_box = tk.Frame(parent, bg=CARD)
        camera_box.pack(fill="x", padx=14, pady=8)
        tk.Label(camera_box, text="Camera ▾", bg=CARD, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=12, pady=(10, 2)
        )
        cam_select = ttk.Combobox(camera_box, textvariable=self.enroll_camera,
                                  values=["RTSP Camera", "Laptop Webcam"], state="readonly", width=24)
        cam_select.pack(fill="x", padx=12, pady=(0, 12))

        style_button(parent, "C — Capture", self.enroll_capture, "#1f7a4b", width=24).pack(padx=14, pady=8)
        style_button(parent, "Esc — Cancel", self.enroll_cancel, "#9d6323", width=24).pack(padx=14, pady=8)
        style_button(parent, "Q — Quit", self.enroll_quit, "#59667a", width=24).pack(padx=14, pady=8)

        type_box = tk.Frame(parent, bg=CARD)
        type_box.pack(fill="x", padx=14, pady=(18, 8))
        tk.Label(type_box, text="Typing space", bg=CARD, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=12, pady=(10, 2)
        )
        self.enroll_name = tk.Entry(type_box, bg="#0a1220", fg=TEXT, insertbackground=TEXT, relief="flat")
        self.enroll_name.insert(0, "KDessai")
        self.enroll_name.pack(fill="x", padx=12, pady=(0, 12), ipady=8)

        style_button(parent, "Enter", self.enroll_save, "#1d6991", width=24).pack(padx=14, pady=(8, 8))

        tk.Label(parent, text="Buttons simulate the keyboard flow\nused in your enrollment script.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left").pack(
            anchor="w", padx=16, pady=(16, 0)
        )

    def enroll_capture(self):
        camera = self.enroll_camera.get()
        self.enroll_console.append(f"[{now_str()}] C pressed")
        self.enroll_console.append(f"Selected camera: {camera}")
        self.enroll_capture_panel.configure(bg="#10263a")
        for w in self.enroll_capture_panel.winfo_children():
            w.destroy()
        tk.Label(self.enroll_capture_panel, text="Captured image", bg="#10263a", fg=TEXT,
                 font=("Segoe UI", 26, "bold")).pack(expand=True)

    def enroll_save(self):
        name = self.enroll_name.get().strip()
        if not name:
            messagebox.showwarning("Enroll", "Please type a name first.")
            return
        self.enroll_console.append(f"[{now_str()}] Enter pressed")
        self.enroll_console.append(f"Saved person: {name}")
        self.enroll_capture_panel.configure(bg="#123425")
        for w in self.enroll_capture_panel.winfo_children():
            w.destroy()
        tk.Label(self.enroll_capture_panel, text=f"Saved: {name}", bg="#123425", fg=TEXT,
                 font=("Segoe UI", 22, "bold")).pack(expand=True)

    def enroll_cancel(self):
        self.enroll_console.append(f"[{now_str()}] Esc pressed")
        self.enroll_console.append("Cancelled.")
        self.enroll_capture_panel.configure(bg="#2f1e14")
        for w in self.enroll_capture_panel.winfo_children():
            w.destroy()
        tk.Label(self.enroll_capture_panel, text="Cancelled", bg="#2f1e14", fg=TEXT,
                 font=("Segoe UI", 26, "bold")).pack(expand=True)

    def enroll_quit(self):
        self.apply_scene("detect")

    # ---------- MANAGE ----------
    def build_manage_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["manage"] = frame
        scrollable = make_scrollable_frame(frame)

        preview_shell = tk.Frame(scrollable, bg=PANEL)
        preview_shell.pack(fill="both", expand=True, padx=14, pady=14)

        tk.Label(preview_shell, text="Database preview", bg=PANEL, fg="#bfb1ff",
                 font=("Segoe UI", 12, "bold"), anchor="w").pack(fill="x", padx=16, pady=(14, 6))

        tk.Label(preview_shell, text="This area uses the whole panel for database viewing.",
                 bg=PANEL, fg="#7f95b6", font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=16, pady=(0, 10))

        preview_surface = tk.Frame(preview_shell, bg="#09101f", highlightthickness=1, highlightbackground="#2a3c57")
        preview_surface.pack(padx=16, pady=(0, 16))
        preview_surface.config(width=1500, height=500)
        preview_surface.pack_propagate(False)

        preview_text_wrap = tk.Frame(preview_surface, bg="#09101f")
        preview_text_wrap.pack(fill="both", expand=True, padx=10, pady=10)

        self.db_scroll = tk.Scrollbar(preview_text_wrap, orient="vertical")
        self.db_scroll.pack(side="right", fill="y")

        self.db_text = ReadOnlyText(
            preview_text_wrap,
            bg="#09101f",
            fg=TEXT,
            relief="flat",
            bd=0,
            font=("Consolas", 11),
            wrap="word",
            padx=10,
            pady=10,
            yscrollcommand=self.db_scroll.set,
        )
        self.db_text.pack(side="left", fill="both", expand=True)
        self.db_scroll.config(command=self.db_text.yview)

        bottom_strip = tk.Frame(preview_shell, bg="#101a2d")
        bottom_strip.pack(fill="x", padx=16, pady=(0, 16))
        self.manage_hint = tk.Label(
            bottom_strip,
            text="Total people enrolled: 2",
            bg="#101a2d",
            fg="#cdd9ff",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=12,
            pady=8,
        )
        self.manage_hint.pack(fill="x")

        self.refresh_db_view()

        console_card = tk.Frame(scrollable, bg=PANEL)
        console_card.pack(fill="x", padx=14, pady=(0, 14))
        manage_lines = [
            "==============================",
            "       DATABASE MANAGER",
            "==============================",
            "Total people enrolled: 2",
            "------------------------------",
            "  1. KDessai  (5 photo(s))",
            "  2. Kdessai  (2 photo(s))",
            "------------------------------",
            "  D — Delete a person",
            "  C — Clear entire database",
            "  Q — Quit",
            "==============================",
            "Enter choice: D",
        ]
        self.manage_console = ConsolePanel(console_card, "Manage DB terminal", manage_lines, height=25, show_entry=True)
        self.manage_console.pack(fill="both", expand=True)

    def refresh_db_view(self):
        sample = [
            "==============================",
            "       DATABASE MANAGER",
            "==============================",
            "Total people enrolled: 2",
            "------------------------------",
            "  1. KDessai  (5 photo(s))",
            "  2. Kdessai  (2 photo(s))",
            "------------------------------",
            "  D — Delete a person",
            "  C — Clear entire database",
            "  Q — Quit",
            "==============================",
        ]
        self.db_text.delete("1.0", "end")
        self.db_text.insert("end", "\n".join(sample) + "\n")

    def build_manage_rail(self, parent):
        tk.Label(parent, text="Database actions", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=16, pady=(0, 10))

        style_button(parent, "Delete selected", self.manage_delete, "#9a3750", width=24).pack(padx=14, pady=8)
        style_button(parent, "Clear database", self.manage_clear, "#9d6b23", width=24).pack(padx=14, pady=8)
        style_button(parent, "Refresh list", self.manage_refresh, "#175f8e", width=24).pack(padx=14, pady=8)
        style_button(parent, "Quit manager", self.manage_quit, "#59667a", width=24).pack(padx=14, pady=8)

        cmd_box = tk.Frame(parent, bg=CARD)
        cmd_box.pack(fill="x", padx=14, pady=(18, 8))
        tk.Label(cmd_box, text="Command", bg=CARD, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=12, pady=(10, 2)
        )
        self.manage_entry = tk.Entry(cmd_box, bg="#0a1220", fg=TEXT, insertbackground=TEXT, relief="flat")
        self.manage_entry.insert(0, "D")
        self.manage_entry.pack(fill="x", padx=12, pady=(0, 12), ipady=8)
        style_button(parent, "Enter", self.manage_enter, "#1d6991", width=24).pack(padx=14, pady=(8, 8))

    def manage_delete(self):
        self.manage_console.append(f"[{now_str()}] Delete selected pressed")
        self.manage_console.append("Enter the number of the person to delete:")
        self.manage_console.append("Number: 1")
        self.manage_console.append("Are you sure you want to delete 'KDessai'? (yes/no): yes")
        self.manage_console.append("'KDessai' deleted and database saved.")
        self.manage_hint.config(text="Total people enrolled: 1")
        self.db_text.insert("end", "[Delete selected]\n")
        self.db_text.see("end")

    def manage_clear(self):
        self.manage_console.append(f"[{now_str()}] Clear database pressed")
        self.manage_console.append("Entire database cleared.")
        self.manage_hint.config(text="Total people enrolled: 0")
        self.db_text.delete("1.0", "end")
        self.db_text.insert("end", "Database cleared.\n")

    def manage_refresh(self):
        self.refresh_db_view()
        self.manage_console.append(f"[{now_str()}] Refresh list pressed")
        self.manage_console.append("Database list refreshed.")

    def manage_quit(self):
        self.apply_scene("detect")

    def manage_enter(self):
        cmd = self.manage_entry.get().strip().upper()
        if cmd == "D":
            self.manage_delete()
        elif cmd == "C":
            self.manage_clear()
        elif cmd == "Q":
            self.manage_quit()
        else:
            messagebox.showinfo("Manage DB", f"Command '{cmd}' is not recognized in demo mode.")

    # ---------- TELEGRAM ----------
    def build_telegram_scene(self):
        frame = tk.Frame(self.scene_container, bg=BG)
        self.scenes["telegram"] = frame
        scrollable = make_scrollable_frame(frame)

        grid = tk.Frame(scrollable, bg=BG)
        grid.pack(fill="both", expand=True)
        grid.grid_columnconfigure(0, weight=2)
        grid.grid_columnconfigure(1, weight=2)

        left_col = tk.Frame(grid, bg=BG)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left_col.grid_rowconfigure(0, weight=1)
        left_col.grid_rowconfigure(1, weight=1)
        left_col.grid_rowconfigure(2, weight=1)
        left_col.grid_columnconfigure(0, weight=1)

        tel1_lines = [
            "Telegram Bot Console",
            "Status: Connected to bot API",
            "Pairing DB: pairing.json",
            "Device DB: devices.json",
            "Alerts: Ready",
            "",
            "Last action: Pair code generated",
            "Next: Send /pair code to device",
        ]
        tel2_lines = [
            "Telegram Activity Log",
            "------------------------------",
            "Incoming message: /start",
            "Incoming message: /pair A7K9P2",
            "Device linked successfully",
            "",
            "Waiting for alerts...",
        ]
        tel3_lines = [
            "Telegram Monitoring",
            "------------------------------",
            "Folder watcher: active",
            "Latest image: none",
            "Send photo to paired chat when updated",
        ]

        self.tele1 = ConsolePanel(left_col, "Terminal 1 • Telegram I/O", tel1_lines, height=25, width=165, show_entry=False)
        self.tele1.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        self.tele2 = ConsolePanel(left_col, "Terminal 2 • Telegram I/O", tel2_lines, height=25, width=165, show_entry=False)
        self.tele2.grid(row=1, column=0, sticky="nsew", pady=8)
        self.tele3 = ConsolePanel(left_col, "Terminal 3 • Telegram I/O", tel3_lines, height=25, width=165, show_entry=False)
        self.tele3.grid(row=2, column=0, sticky="nsew", pady=(8, 0))

        mid_col = tk.Frame(grid, bg=BG)
        mid_col.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        mid_col.grid_rowconfigure(0, weight=2)
        mid_col.grid_rowconfigure(1, weight=1)
        mid_col.grid_columnconfigure(0, weight=1)

    def refresh_tele_db(self):
        data = [
            "Telegram DB",
            "------------------------------",
            "Device: DCS-F5615-L1C",
            "Chat ID: linked",
            "Status: paired",
            "",
            "Alert routing: enabled",
            "Folder watcher: active",
        ]
        self.tele_db_text.delete("1.0", "end")
        self.tele_db_text.insert("end", "\n".join(data) + "\n")

    def build_telegram_rail(self, parent):
        tk.Label(parent, text="Telegram actions", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=16, pady=(0, 10))

        type_box = tk.Frame(parent, bg=CARD)
        type_box.pack(fill="x", padx=14, pady=(18, 8))
        
        style_button(parent, "Start tele 1,2,3", self.telegram_start_all, "#9c6a20", width=24).pack(padx=14, pady=8)
        style_button(parent, "Stop tele 1,2,3", self.telegram_stop_all, "#a63b46", width=24).pack(padx=14, pady=8)

        tk.Label(parent, text="Buttons help with the syntax,\nbut typing still works.",
                 bg=PANEL, fg="#8ba7c7", font=("Segoe UI", 9), justify="left").pack(
            anchor="w", padx=16, pady=(16, 0)
        )

    def telegram_start_all(self):
        self.tele1.append(f"[{now_str()}] Start tele 1,2,3")
        self.tele2.append("Terminal 2 started.")
        self.tele3.append("Terminal 3 started.")
        self.tele1.append("Terminals 1,2,3 are active.")
        self.tele2.append("Terminals 1,2,3 are active.")
        self.tele3.append("Terminals 1,2,3 are active.")

    def telegram_stop_all(self):
        self.tele1.append(f"[{now_str()}] Stop tele 1,2,3")
        self.tele2.append("Terminal 2 stopped.")
        self.tele3.append("Terminal 3 stopped.")
        self.tele1.append("Terminals 1,2,3 are stopped.")
        self.tele2.append("Terminals 1,2,3 are stopped.")
        self.tele3.append("Terminals 1,2,3 are stopped.")

    
if __name__ == "__main__":
    root = tk.Tk()
    app = DashboardApp(root)
    root.mainloop()