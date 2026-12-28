"""Typeset the working paper from its Markdown and generated figures.

Run python -m research.figures --fairness first.
Page boundaries are the Markdown
horizontal rules. A page that no longer fits raises an error before saving.
"""
from html import escape
from pathlib import Path
import re

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = A4
LEFT = 55
MEASURE = WIDTH - 2 * LEFT
INK = "#202A28"
TEAL = "#006B5E"
SUBTLE = "#485754"
RULE = "#B8C6BF"
FONTS = {"body": "DejaVuSerif", "strong": "DejaVuSerif-Bold", "head": "DejaVuSans-Bold",
         "sans": "DejaVuSans", "code": "DejaVuSansMono"}


def rich_text(source):
    """Only the paper's simple inline links, bold and command spans are supported."""
    def link(match):
        label, target = match.groups()
        if target.startswith("https://"):
            return f'<a href="{target}" color="{TEAL}" underline="1">{label}</a>'
        if not (HERE / target).is_file():
            raise FileNotFoundError(target)
        return label

    result = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, escape(source))
    result = re.sub(r"\*\*([^*]+)\*\*", r'<font name="strong">\1</font>', result)
    return re.sub(r"`([^`]+)`", r'<font name="code" size="9.4">\1</font>', result)


def text_block(canvas, text, y, font="body", size=10.6, leading=15.6, color=INK, bullet=False):
    style = ParagraphStyle("copy", fontName=font, fontSize=size, leading=leading,
                           textColor=colors.HexColor(color), splitLongWords=False,
                           leftIndent=16 if bullet else 0, bulletIndent=3)
    paragraph = Paragraph(rich_text(text), style, bulletText="•" if bullet else None)
    _, height = paragraph.wrap(MEASURE, HEIGHT)
    paragraph.drawOn(canvas, LEFT, y - height)
    return y - height - (5 if bullet else 10)


def draw_table(canvas, block, y):
    rows = [[cell.strip() for cell in line.strip("|").split("|")]
            for line in block.splitlines()]
    rows.pop(1)
    widths = [74, 130, 114] if len(rows[0]) == 4 else [118] * (len(rows[0]) - 1)
    table = Table(rows, colWidths=[MEASURE - sum(widths), *widths], rowHeights=22)
    table.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "head", 8.9),
        ("FONT", (0, 1), (0, -1), "sans", 9.4),
        ("FONT", (1, 1), (-1, -1), "code", 9.4),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5EFEA")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor(RULE)),
    ]))
    _, height = table.wrap(MEASURE, HEIGHT)
    table.drawOn(canvas, LEFT, y - height)
    return y - height - 13


def render(canvas, source, page, count):
    canvas.setFont("head", 9)
    canvas.setFillColor(colors.HexColor(TEAL))
    canvas.drawString(LEFT, HEIGHT - 40, "ZER    /    NAVIGATION RESEARCH")
    canvas.setFont("sans", 9)
    canvas.drawRightString(WIDTH - LEFT, HEIGHT - 40, "Working paper     /     Simulation study")
    canvas.setStrokeColor(colors.HexColor(RULE))
    canvas.setLineWidth(0.6)
    for position in (HEIGHT - 52, 50):
        canvas.line(LEFT, position, WIDTH - LEFT, position)
    canvas.setFillColor(colors.HexColor(SUBTLE))
    canvas.drawString(LEFT, 32, "Search cost, learning updates and transfer")
    canvas.setFont("code", 9)
    canvas.drawRightString(WIDTH - LEFT, 32, f"{page:02d} / {count:02d}")
    y = HEIGHT - 70
    for index, block in enumerate(source.strip().split("\n\n")):
        if block.startswith("# "):
            y = text_block(canvas, block[2:], y, "head", 24, 29)
        elif block.startswith("*ZER "):
            continue  # Rendered in the running header.
        elif block.startswith("## "):
            if index:
                y = text_block(canvas, block[3:], y - 4, "head", 13, 16, TEAL)
            else:
                y = text_block(canvas, block[3:], y, "head", 19, 24)
        elif block.startswith("!["):
            caption, filename = re.fullmatch(r"!\[(.+)\]\(([^)]+)\)", block).groups()
            image = ImageReader(str(HERE / filename))
            w, h = image.getSize()
            height = MEASURE * h / w
            y -= height
            canvas.drawImage(image, LEFT, y, width=MEASURE, height=height)
            y = text_block(canvas, caption, y - 6, "sans", 9.1, 12, SUBTLE)
        elif block.startswith("|"):
            y = draw_table(canvas, block, y)
        elif block.startswith("- "):
            for item in block[2:].split("\n- "):
                y = text_block(canvas, item, y, bullet=True)
            y -= 5
        elif re.match(r"^\[\d+\]", block):
            y = text_block(canvas, block, y, "sans", 9, 12.5)
        else:
            y = text_block(canvas, block, y)
    if y < 44:
        raise ValueError(f"Page {page} exceeds the text area by {44-y:.1f} points")
    print(f"Page {page} | {y-44:.1f} pt available")
    canvas.showPage()


def main():
    for alias, face in FONTS.items():
        font_path = Path(get_data_path()) / "fonts" / "ttf" / f"{face}.ttf"
        pdfmetrics.registerFont(TTFont(alias, str(font_path)))
    source = (HERE / "paper.md").read_text(encoding="utf-8")
    pages = source.split("\n---\n")
    canvas = Canvas(str(HERE / "paper.pdf"), pagesize=A4, invariant=True)
    canvas.setTitle(source.splitlines()[0][2:])
    canvas.setAuthor("")
    canvas.setSubject("Simulation study of skill discovery, transfer and navigation")
    for index, page in enumerate(pages, 1):
        render(canvas, page, index, len(pages))
    canvas.save()


if __name__ == "__main__":
    main()
