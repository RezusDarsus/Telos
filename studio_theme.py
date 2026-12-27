"""Shared desktop colors and ttk controls for both simulation viewers."""

from tkinter import ttk

BG = "#efefea"
PAPER = "#fafbf7"
INK = "#202a28"
MUTED = "#53605b"
LINE = "#c9cec8"
ACCENT = "#006b5e"
CANVAS = "#e6e9e3"
WALL = "#35423f"
HAZARD = "#b9471b"
GOAL = ACCENT
GOLD = "#efc862"
FONT = "Segoe UI"
MONO = "Consolas"


def apply_theme(root):
    """Use the portable Tk theme so the OS does not override control colors."""
    root.configure(bg=BG)
    root.option_add("*TCombobox*Listbox.font", (FONT, -14))
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=(FONT, -14), background=BG, foreground=INK,
                    bordercolor=LINE, lightcolor=LINE, darkcolor=LINE,
                    focuscolor=ACCENT, selectbackground=ACCENT, selectforeground="white")
    style.configure("TButton", padding=(10, 5), background=PAPER, relief="flat")
    style.map("TButton", background=[("disabled", BG), ("pressed", LINE), ("active", CANVAS)],
              foreground=[("disabled", MUTED)])
    style.configure("Accent.TButton", background=ACCENT, foreground="white",
                    bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT, focuscolor="white")
    style.map("Accent.TButton", background=[("disabled", LINE), ("pressed", "#004338"),
                                           ("active", "#00594d")], foreground=[("disabled", MUTED)])
    for control in ("TCombobox", "TEntry"):
        style.configure(control, padding=(6, 4), fieldbackground=PAPER,
                        arrowsize=14, arrowcolor=INK)
        style.map(control, fieldbackground=[("readonly", PAPER)], bordercolor=[("focus", ACCENT)],
                  selectbackground=[("!focus", PAPER)], selectforeground=[("!focus", INK)])
    style.configure("TCheckbutton", background=PAPER, indicatorbackground=PAPER,
                    indicatorforeground=ACCENT)
    style.map("TCheckbutton", background=[("active", CANVAS)])
    style.configure("TScale", background=ACCENT, troughcolor=CANVAS, bordercolor=LINE)
    style.map("TScale", background=[("active", "#00594d")])
    return style
