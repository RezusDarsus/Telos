"""Capture only the project's own Tk client areas on Windows.

Run from the repository root with python -m research.capture_viewers.
Use --scale 125 to test Tk's point-to-pixel scaling without changing OS settings.
"""
from __future__ import annotations

import argparse
import ctypes as c
from ctypes import wintypes as wt
import os
from pathlib import Path
import tkinter as tk

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCREENS = Path(__file__).parent / "screens"
MODES = ("warehouse", "grid", "mujoco", "transfer")


def client_image(root: tk.Tk) -> Image.Image:
    """Use a private GDI bitmap and a process-checked handle. No screen capture."""
    user, gdi = c.windll.user32, c.windll.gdi32
    hwnd = wt.HWND(root.winfo_id())
    pid = wt.DWORD()
    if not hwnd.value or not user.GetWindowThreadProcessId(hwnd, c.byref(pid)) or pid.value != os.getpid():
        raise RuntimeError("Refusing to capture a window of unknown ownership")
    width, height = root.winfo_width(), root.winfo_height()
    user.GetDC.restype = gdi.CreateCompatibleDC.restype = wt.HDC
    gdi.CreateCompatibleBitmap.restype = wt.HBITMAP
    gdi.SelectObject.restype = wt.HANDLE
    dc = wt.HDC(user.GetDC(hwnd))
    if not dc.value:
        raise OSError("Could not open Tk window drawing context")
    memory_dc = bitmap = old = None
    try:
        memory_dc = wt.HDC(gdi.CreateCompatibleDC(dc))
        bitmap = wt.HBITMAP(gdi.CreateCompatibleBitmap(dc, width, height))
        if not memory_dc or not bitmap:
            raise OSError("Could not create private drawing surface")
        old = wt.HANDLE(gdi.SelectObject(memory_dc, bitmap))
        if not old or not user.PrintWindow(hwnd, memory_dc, 3):  # client only + full content
            raise OSError("Tk did not paint its client area")
        gdi.SelectObject(memory_dc, old)
        old = None
        pixels = c.create_string_buffer(width * height * 4)
        # BITMAPINFOHEADER, top-down with one plane and 32 bits per pixel.
        info = (wt.LONG * 10)(40, width, -height, (32 << 16) | 1)
        if gdi.GetDIBits(memory_dc, bitmap, 0, height, pixels, info, 0) != height:
            raise OSError("Incomplete client bitmap")
        image = Image.frombytes("RGB", (width, height), pixels.raw, "raw", "BGRX")
        if image.getcolors(12) is not None:
            raise RuntimeError("Empty Tk client area")
        return image
    finally:
        if old:
            gdi.SelectObject(memory_dc, old)
        if bitmap:
            gdi.DeleteObject(bitmap)
        if memory_dc:
            gdi.DeleteDC(memory_dc)
        user.ReleaseDC(hwnd, dc)


def capture(mode, width, height, scale, output):
    root = tk.Tk()
    root.withdraw()
    root.overrideredirect(True)
    root.attributes('-alpha', 0.0)
    failures = []
    root.report_callback_exception = lambda _, error, trace: failures.append(error)
    try:
        root.tk.call("tk", "scaling", (96 / 72) * scale / 100)
        if mode == "grid":
            from robotics.studio import Studio
            viewer = Studio(root, RESULTS, "library-factorial")
            sample = "Library-adaptive-updated_p50_s400"
            if sample in viewer.run_combo["values"]:
                viewer.run_name.set(sample)
                viewer.change_run()
        else:
            from embodied.studio import Viewer
            folder = {"warehouse": "embodied-replication", "mujoco": "mujoco-replication",
                      "transfer": "transfer-validation"}[mode]
            viewer = Viewer(root, RESULTS / folder)
            if mode == "warehouse":
                viewer.run_name.set("lifelong_s20")
                viewer.load_run()
                viewer.episode.set("warehouse return")
                viewer.load_episode()
        if not viewer.frames:
            raise RuntimeError(f"No replay for {mode}")
        root.geometry(f"{width}x{height}+24000+24000")
        root.deiconify()
        root.update()
        index = 30 if mode == "warehouse" else len(viewer.frames) // 2
        viewer.seek(index)
        root.update()
        if failures:
            raise failures[0]
        image = client_image(root)
        if image.size != (width, height):
            raise RuntimeError(f"Expected {width}x{height}, got {image.size}")
        output.mkdir(parents=True, exist_ok=True)
        suffix = "" if (width, height, scale) == (1280, 720, 100) else f"-{width}x{height}-{scale}"
        path = output / f"{mode}{suffix}.png"
        image.save(path)
        print(f"{mode} step {index}, Tk scaling {root.tk.call('tk','scaling'):.3f}: {path}")
    finally:
        for task in root.tk.splitlist(root.tk.call("after", "info")):
            root.after_cancel(task)
        root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, nargs="+", default=MODES[:3])
    parser.add_argument("--size", nargs=2, type=int, default=(1280, 720), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--scale", type=int, choices=(100, 125, 150), default=100)
    parser.add_argument("--output", type=Path, default=SCREENS)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This verification tool requires Windows")
    for mode in args.mode:
        capture(mode, *args.size, args.scale, args.output)


if __name__ == "__main__":
    main()


