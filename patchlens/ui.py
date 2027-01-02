"""Local desktop workspace. Camera access always starts with an explicit click."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

import cv2 as cv


from .demo import demo_frame
from .detector import Reference
from .monitors import Zone
from .session import Settings, export_report
from .sources import STILLS, VIDEOS, SourceError, read_image, validate_stream
from .worker import Worker

BASE = "#10171e"
PANEL = "#19232e"
FAINT = "#263644"
BORDER = "#35495a"
INK = "#f0f5fa"
MUTED = "#aebfce"
MINT = "#69e0bf"
GOLD = "#ffb36c"
BLUE = "#90c8ff"
FACE = "Segoe UI"


def label(parent, text, color=INK, size=10, bold=False, **kwargs):
    font = (FACE, size, "bold" if bold else "normal")
    return tk.Label(parent, text=text, anchor="w", bg=parent["bg"],
                    fg=color, font=font, bd=0, **kwargs)


def button(parent, text, command, main=False):
    return tk.Button(parent, text=text, command=command, relief="flat", bd=0,
                     bg=MINT if main else FAINT, fg=BASE if main else INK,
                     activebackground=BLUE, activeforeground=BASE, cursor="hand2",
                     disabledforeground="#254c46" if main else MUTED, font=(FACE, 10, "bold"),
                     padx=13, pady=7, highlightthickness=0)


def elapsed(t):
    return f"{int(t)//60:02}:{int(t)%60:02}"


class Workspace:
    def __init__(self, root):
        self.root = root
        root.title("PatchLens  /  Local camera monitor")
        root.configure(bg=BASE)
        root.geometry("1140x760")
        root.minsize(950, 675)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.worker = None
        self.report = None
        self.reference = None
        self.kind = "Preview"
        self.frame = demo_frame(0)
        self.bounds = None
        self.marking = False
        self.anchor = None
        self.zone = Zone()
        self.screen = tk.BooleanVar(value=True)
        self.motion = tk.BooleanVar(value=True)
        self.health = tk.BooleanVar(value=True)
        self.score = tk.IntVar(value=78)
        self.locked = []
        self.shown = -1
        self.make_header()
        self.make_footer()
        body = tk.Frame(root, bg=BASE)
        body.pack(fill="both", expand=True, padx=22, pady=10)
        side = tk.Frame(body, bg=PANEL, width=287)
        side.pack(side="right", fill="y", padx=(16, 0))
        side.pack_propagate(False)
        self.make_controls(side)
        left = tk.Frame(body, bg=BASE)
        left.pack(fill="both", expand=True)
        self.make_player(left)
        self.root.after(40, self.tick)

    def make_header(self):
        top = tk.Frame(self.root, bg=BASE)
        top.pack(fill="x", padx=22, pady=(16, 12))
        icon = tk.Canvas(top, width=39, height=38, bg=BASE, highlightthickness=0)
        icon.pack(side="left", padx=(0, 8))
        for x, y, dx, dy in [(3, 3, 8, 8), (34, 3, -8, 8), (3, 34, 8, -8), (34, 34, -8, -8)]:
            icon.create_line(x + dx, y, x, y, x, y + dy, fill=MINT, width=3)
        icon.create_oval(12, 12, 25, 25, fill=MINT, outline="")
        label(top, "PatchLens", size=19, bold=True).pack(side="left")
        label(top, "  /  Local monitor", MUTED, 11).pack(side="left")
        label(top, "ON DEVICE    •    NO RECORDING", MINT, 9, True).pack(side="right")
        actions = tk.Frame(self.root, bg=BASE)
        actions.pack(fill="x", padx=22, pady=(0, 4))
        for caption, callback in (("Run demo", lambda: self.launch("Demo")),
                                  ("Webcam", self.webcam), ("Open file", self.file),
                                  ("CCTV stream", self.stream)):
            widget = button(actions, caption, callback, caption == "Run demo")
            widget.pack(side="left", padx=(0, 8))
            self.locked.append(widget)
        self.stop_btn = button(actions, "Stop", self.stop)
        self.stop_btn.pack(side="right")
        self.pause_btn = button(actions, "Pause", self.pause)
        self.pause_btn.pack(side="right", padx=8)
        self.stop_btn.config(state="disabled")
        self.pause_btn.config(state="disabled")

    def make_footer(self):
        bar = tk.Frame(self.root, bg=BASE)
        bar.pack(side="bottom", fill="x", padx=22, pady=(0, 13))
        self.hint = label(bar, "Choose Run demo to try the simulated feed. No camera is open.", MUTED, 10)
        self.hint.pack(side="left")
        button(bar, "Help", self.help).pack(side="right")

    def make_controls(self, side):
        label(side, "Analysis", size=14, bold=True).pack(fill="x", padx=15, pady=(12, 3))
        self.readings = {}
        for name, variable, default in (("Patch screening", self.screen, "No frame analyzed"),
                                        ("Motion", self.motion, "Full frame"),
                                        ("Camera health", self.health, "Awaiting input")):
            check = tk.Checkbutton(side, text=name, variable=variable, bg=PANEL,
                                   fg=INK, disabledforeground=MUTED, selectcolor=BASE, activebackground=PANEL,
                                   activeforeground=MINT, font=(FACE, 11, "bold"), anchor="w")
            check.pack(fill="x", padx=11, pady=(6, 0))
            self.locked.append(check)
            readout = label(side, default, MUTED, 10)
            readout.pack(fill="x", padx=(37, 8))
            self.readings[name] = readout
        tk.Frame(side, height=1, bg=BORDER).pack(fill="x", padx=15, pady=12)
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x", padx=15)
        label(row, "Texture threshold", INK, 10, True).pack(side="left")
        current = label(row, "0.78", MINT, 10, True)
        current.pack(side="right")
        slider = tk.Scale(side, from_=50, to=99, variable=self.score, orient="horizontal",
                          command=lambda x: current.config(text=f"{int(x)/100:.2f}"),
                          bg=PANEL, troughcolor=BASE, activebackground=MINT,
                          highlightthickness=0, showvalue=False, bd=0, sliderlength=18)
        slider.pack(fill="x", padx=15, pady=(6, 2))
        self.locked.append(slider)
        label(side, "Higher values show fewer candidates.", MUTED, 9).pack(fill="x", padx=15)
        self.ref_btn = button(side, "Add reference image", self.reference_dialog)
        self.ref_btn.pack(fill="x", padx=15, pady=(12, 5))
        self.locked.append(self.ref_btn)
        self.zone_btn = button(side, "Draw motion zone", self.choose_zone)
        self.zone_btn.pack(fill="x", padx=15, pady=(3, 6))
        self.locked.append(self.zone_btn)
        label(side, "Adjust controls while stopped.\nReview flagged areas yourself.\nScores can be wrong.", MUTED, 9,
              justify="left").pack(fill="x", padx=15, pady=5)

    def make_player(self, left):
        header = tk.Frame(left, bg=PANEL)
        header.pack(fill="x")
        self.source_text = label(header, "DEMO PREVIEW", MINT, 9, True)
        self.source_text.pack(side="left", padx=12, pady=8)
        self.time_text = label(header, "800 × 450", MUTED, 9)
        self.time_text.pack(side="right", padx=12)
        log = tk.Frame(left, bg=PANEL)
        log.pack(side="bottom", fill="x", pady=(12, 0))
        row = tk.Frame(log, bg=PANEL)
        row.pack(fill="x", padx=12, pady=(8, 5))
        self.event_title = label(row, "Session events", INK, 11, True)
        self.event_title.pack(side="left")
        self.export_btn = button(row, "Export report", self.export)
        self.export_btn.pack(side="right")
        self.export_btn.config(state="disabled")
        self.events = tk.Listbox(log, height=4, bg=PANEL, fg=MUTED, font=("Consolas", 10),
                                 selectbackground=FAINT, relief="flat", highlightthickness=0)
        self.events.pack(fill="x", padx=12, pady=(0, 10))
        self.events.insert("end", "Alerts will appear here, newest first.")
        self.canvas = tk.Canvas(left, bg="#070c10", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)

    def draw(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(w, h) < 5:
            return
        fh, fw = self.frame.shape[:2]
        ratio = min(w / fw, h / fh)
        size = max(1, round(fw * ratio)), max(1, round(fh * ratio))
        rgb = cv.cvtColor(cv.resize(self.frame, size), cv.COLOR_BGR2RGB)
        header = f"P6 {size[0]} {size[1]} 255\n".encode("ascii")
        self.photo = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
        x, y = (w - size[0]) // 2, (h - size[1]) // 2
        self.bounds = x, y, size[0], size[1]
        self.canvas.delete("all")
        self.canvas.create_image(x, y, image=self.photo, anchor="nw")
        if not self.worker and self.zone != Zone():
            l, t, r, b = self.zone.pixels(*size)
            self.canvas.create_rectangle(x+l, y+t, x+r, y+b, outline=BLUE, width=2)

    def choose_zone(self):
        if self.marking or self.zone != Zone():
            self.marking = False
            self.zone = Zone()
            self.zone_btn.config(text="Draw motion zone")
            self.canvas.config(cursor="")
            self.hint.config(text="Motion will use the full frame.")
            self.draw()
        else:
            self.marking = True
            self.canvas.config(cursor="crosshair")
            self.zone_btn.config(text="Cancel drawing")
            self.hint.config(text="Drag a rectangle on the preview. Only motion uses this area.")

    def press(self, event):
        if self.marking and self.bounds:
            self.anchor = (event.x, event.y)

    def drag(self, event):
        if self.marking and self.anchor:
            self.canvas.delete("selection")
            self.canvas.create_rectangle(*self.anchor, event.x, event.y,
                                         outline=MINT, width=2, tags="selection")

    def release(self, event):
        if not self.marking or not self.anchor:
            return
        x, y, w, h = self.bounds
        x1, x2 = sorted((self.anchor[0], event.x))
        y1, y2 = sorted((self.anchor[1], event.y))
        self.anchor = None
        try:
            self.zone = Zone(max(0, (x1-x)/w), max(0, (y1-y)/h),
                             min(1, (x2-x)/w), min(1, (y2-y)/h))
        except ValueError:
            self.hint.config(text="Draw a larger rectangle inside the video.")
            self.draw()
            return
        self.marking = False
        self.zone_btn.config(text="Clear motion zone")
        self.canvas.config(cursor="")
        self.hint.config(text="Zone saved for the next input. Clear it when changing viewpoints.")
        self.draw()

    def webcam(self):
        value = simpledialog.askinteger("Webcam", "Camera number (usually 0)",
                                        initialvalue=0, minvalue=0, maxvalue=9, parent=self.root)
        if value is not None:
            self.launch("Webcam", value)

    def stream(self):
        value = simpledialog.askstring("Private CCTV stream",
                "Use your own local camera, e.g. rtsp://192.168.1.20:554/live\n"
                "Paste the full address. Use a viewer account on a trusted network.\n"
                "The input stays hidden. Plain RTSP can expose video in transit.",
                show="*", parent=self.root)
        if value:
            try:
                self.launch("CCTV", validate_stream(value.strip()))
            except SourceError as exc:
                messagebox.showerror("Check address", str(exc))

    def file(self):
        name = filedialog.askopenfilename(title="Open a trusted local image or video",
                    filetypes=[("Media", " ".join("*"+ext for ext in sorted(STILLS | VIDEOS)))])
        if name:
            self.launch("Image" if Path(name).suffix.lower() in STILLS else "Video", name)

    def reference_dialog(self):
        if self.reference:
            self.reference = None
            self.ref_btn.config(text="Add reference image")
            self.hint.config(text="Reference cleared.")
            return
        name = filedialog.askopenfilename(title="Select a tightly cropped square pattern",
                        filetypes=[("Images", " ".join("*"+ext for ext in sorted(STILLS)))])
        if not name:
            return
        try:
            self.reference = Reference(read_image(name))
        except (SourceError, ValueError) as exc:
            messagebox.showerror("Reference image", str(exc))
            return
        self.ref_btn.config(text="Remove reference")
        self.hint.config(text="Reference search enabled, even with texture screening off.")

    def launch(self, kind, value=None):
        if self.worker:
            return
        if self.marking:
            self.choose_zone()
        settings = Settings(screen=self.screen.get(), motion=self.motion.get(),
                            health=self.health.get(), threshold=self.score.get()/100, zone=self.zone)
        if not any((settings.screen, settings.health, self.reference, settings.motion and kind != "Image")):
            messagebox.showinfo("Analysis", "Enable a check compatible with this input.")
            return
        self.kind = kind
        self.worker = Worker(kind, value, settings, self.reference)
        self.shown = -1
        self.report = None
        self.export_btn.config(state="disabled")
        self.events.delete(0, "end")
        self.event_title.config(text="Session events")
        self.source_text.config(text=kind.upper() + "   /   OPENING", fg=MUTED)
        self.time_text.config(text="")
        self.frame = demo_frame(0) * 0
        self.draw()
        for readout in self.readings.values():
            readout.config(text="Waiting", fg=MUTED)
        for widget in self.locked:
            widget.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.pause_btn.config(state="normal" if kind in ("Demo", "Video") else "disabled")
        self.hint.config(text="Starting local analysis…")
        self.worker.start()

    def pause(self):
        if self.worker is None:
            return
        if self.worker.paused.is_set():
            self.worker.paused.clear()
            self.pause_btn.config(text="Pause")
        else:
            self.worker.paused.set()
            self.pause_btn.config(text="Resume")
            self.hint.config(text="Playback paused. Resume or stop to change settings.")

    def stop(self):
        if self.worker:
            self.worker.cancel.set()
            self.hint.config(text="Releasing input…")
            self.stop_btn.config(state="disabled")

    def tick(self):
        if self.worker:
            finished = self.worker.done.is_set()
            packet = self.worker.latest()
            if packet is not None:
                self.present(packet)
            if finished:
                self.finish()
        self.root.after(30, self.tick)

    def finish(self):
        error = self.worker.error
        stopped = self.worker.cancel.is_set()
        self.worker = None
        for widget in self.locked:
            widget.config(state="normal")
        self.pause_btn.config(state="disabled", text="Pause")
        self.stop_btn.config(state="disabled")
        state = "ERROR" if error else "STOPPED" if stopped else "COMPLETE"
        self.source_text.config(text=f"{self.kind.upper()}   /   {state}", fg=GOLD if error else MINT)
        self.hint.config(text=error or "Session ended. Export before starting a new input.")
        if error:
            messagebox.showerror("Input stopped", error)

    def present(self, packet):
        self.report = packet.report
        self.frame = packet.image
        self.draw()
        result = packet.result
        state = "REVIEW PATCH" if result.warning else "ANALYZING"
        self.source_text.config(text=f"{self.kind.upper()}   /   {state}",
                                fg=GOLD if result.warning else MINT)
        h, w = self.frame.shape[:2]
        elapsed_s = elapsed(self.report["duration_s"])
        self.time_text.config(text=f"{w} × {h}    /    {packet.fps:.1f} fps    /    {elapsed_s}")
        desc = "No candidates" if self.screen.get() or self.reference else "Off"
        if result.patches:
            top = result.patches[0]
            desc = f"{top.method}   {top.score:.2f}   •   {len(result.patches)} found"
        self.readings["Patch screening"].config(text=desc, fg=GOLD if result.warning else MUTED)
        motion = result.motion
        desc = "Video only" if self.kind == "Image" else "Off"
        if motion:
            desc = f"{motion.changed:.1%} changed"
        self.readings["Motion"].config(text=desc, fg=MINT if result.moving else MUTED)
        quality = result.health
        desc = f"{quality.status}   •   {quality.brightness:.0f}/255" if quality else "Off"
        issue = quality and quality.status != "Normal"
        self.readings["Camera health"].config(text=desc, fg=GOLD if issue else MUTED)
        if self.shown != self.report["event_count"]:
            self.log_events()
        self.export_btn.config(state="normal")
        if self.worker and not self.worker.paused.is_set():
            self.hint.config(text="Export before switching inputs. Reports contain numbers and labels only.")

    def log_events(self):
        self.shown = self.report["event_count"]
        self.events.delete(0, "end")
        self.event_title.config(text=f"Session events  /  {self.shown}")
        for item in reversed(self.report["events"]):
            when = elapsed(item["seconds"])
            desc = item["detail"]
            if item["kind"] == "Motion":
                desc = f"{item['value']:.1%} of area changed"
            if item["kind"] == "Patch":
                desc += f" score {item['value']:.2f}"
            self.events.insert("end", f"{when}    {item['kind']:<9} {desc}")
        if not self.shown:
            self.events.insert("end", "No confirmed events yet.")

    def export(self):
        if not self.report:
            return
        name = filedialog.asksaveasfilename(title="Save a local event summary",
                    initialfile="session.json", defaultextension=".json",
                    filetypes=[("JSON report", "*.json"), ("CSV event rows", "*.csv")])
        if name:
            try:
                export_report(name, self.report)
                self.hint.config(text="Report saved. No images or camera addresses were exported.")
            except (OSError, ValueError):
                messagebox.showerror("Export", "Use a writable location and a .json or .csv filename.")

    def help(self):
        messagebox.showinfo("Using PatchLens",
            "Run demo plays 14 seconds of generated footage. Look for the orange box on the parcel.\n\n"
            "Webcam opens a local device. Stop before changing controls. Drag a motion zone on the "
            "last frame, then reopen that same source.\n\n"
            "Patch screening finds irregular textures. Add a square reference to also search for a "
            "specific pattern. Signs and textiles may trigger either method. Inspect each event.\n\n"
            "Motion compares against a rolling background. Health checks brightness, low detail and "
            "identical frames. Only moving inputs support motion alerts.\n\n"
            "Session reports keep the latest 2,000 events. Export before choosing another input. "
            "Use only trusted files and cameras you have permission to access.")

    def close(self):
        if self.worker:
            self.worker.cancel.set()
        self.root.destroy()


def main():
    root = tk.Tk()
    Workspace(root)
    root.mainloop()
