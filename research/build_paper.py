"""Typeset the working paper and its technical appendix from their Markdown and generated figures.

Run python -m research.figures --fairness and python -m research.contrasts first.
Text flows across pages, and a heading stays with the block that follows it.
"""
from html import escape
from io import BytesIO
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
TOP, BOTTOM = HEIGHT - 70, 56
MEASURE = WIDTH - 2 * LEFT
INK = "#202A28"
TEAL = "#006B5E"
SUBTLE = "#485754"
RULE = "#B8C6BF"
FONTS = {"body": "DejaVuSerif", "strong": "DejaVuSerif-Bold", "slant": "DejaVuSerif-Italic", "head": "DejaVuSans-Bold",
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

    source = source.replace("\n", " ")
    result = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, escape(source))
    result = re.sub(r"\*\*([^*]+)\*\*", r'<font name="strong">\1</font>', result)
    result = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r'<font name="slant">\1</font>', result)
    return re.sub(r"`([^`]+)`", r'<font name="code" size="9.4">\1</font>', result)


def text_block(canvas, text, y, font="body", size=10.6, leading=15.6, color=INK, bullet=False):
    style = ParagraphStyle("copy", fontName=font, fontSize=size, leading=leading,
                           textColor=colors.HexColor(color), splitLongWords=False,
                           leftIndent=16 if bullet else 0, bulletIndent=3)
    paragraph = Paragraph(rich_text(text), style, bulletText="•" if bullet else None)
    _, height = paragraph.wrap(MEASURE, HEIGHT)
    paragraph.drawOn(canvas, LEFT, y - height)
    return y - height - (5 if bullet else 10)


def draw_table(canvas, block, y, largest):
    """Wrapped cells, with column widths that follow the content."""
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in block.splitlines()]
    aligned = [rule.endswith(":") for rule in rows.pop(1)]
    size = largest if len(rows[0]) < 7 else 7.0 if len(rows[0]) < 9 else 6.3

    def needs_at(size, whole):
        """Smallest and preferred width of each column. With whole, number cells stay on one line."""
        needs = []
        for column, right in zip(zip(*rows), aligned):
            widths = [pdfmetrics.stringWidth(cell.replace("*", "").replace("`", ""), "sans", size) for cell in column]
            word = max(pdfmetrics.stringWidth(w, "head", size) for cell in column for w in cell.split() or [""])
            low = max(word, *widths[1:]) if whole and right else word
            needs.append((low + 9, max(word, *widths) + 9))
        return needs

    for smaller, whole in ((0, True), (0.4, True), (0.8, True), (0, False)):
        needs = needs_at(size - smaller, whole)
        spare = MEASURE - sum(low for low, _ in needs)
        if spare >= 0:
            size -= smaller
            break
    else:
        raise ValueError(f"A table is {-spare:.0f} points too wide: {rows[0]}")
    wants = sum(high - low for low, high in needs) or 1
    widths = [low + (high - low) * min(1, spare / wants) for low, high in needs]
    widths[0] += MEASURE - sum(widths)
    cells = [[Paragraph(rich_text(cell), ParagraphStyle(
        "cell", fontName="head" if not line else "sans", fontSize=size, leading=size * 1.32, splitLongWords=False,
        alignment=2 if right else 0, textColor=colors.HexColor(INK))) for cell, right in zip(row, aligned)]
        for line, row in enumerate(rows)]
    drawn = Table(cells, colWidths=widths)
    drawn.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5EFEA")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor(RULE)),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    _, height = drawn.wrap(MEASURE, HEIGHT)
    drawn.drawOn(canvas, LEFT, y - height)
    return y - height - 13


def draw_block(canvas, block, y, first, appendix=False):
    """Draw one Markdown block below y and return the new position. The appendix uses slightly smaller text."""
    size, leading = (9.6, 13.8) if appendix else (10.2, 14.9)
    if block.startswith("# "):
        return text_block(canvas, block[2:], y, "head", 21, 26)
    if block.startswith("## "):
        return text_block(canvas, block[3:], y - (0 if first else 7), "head", 13.5, 17, TEAL)
    if block.startswith("### "):
        return text_block(canvas, block[4:], y - (0 if first else 3), "head", 11, 14)
    if block.startswith("!["):
        caption, filename = re.fullmatch(r"!\[(.+)\]\(([^)]+)\)", block).groups()
        image = ImageReader(str(HERE / filename))
        w, h = image.getSize()
        y -= MEASURE * h / w
        canvas.drawImage(image, LEFT, y, width=MEASURE, height=MEASURE * h / w)
        return text_block(canvas, caption, y - 6, "sans", 9.1, 12, SUBTLE)
    if block.startswith("|"):
        return draw_table(canvas, block, y, 8.2 if appendix else 8.8)
    if re.match(r"(- |\d+\. )", block):
        for item in block.split("\n"):
            marker, text = item.split(" ", 1)
            y = text_block(canvas, text if marker == "-" else f"{marker} {text}", y, size=size, leading=leading,
                           bullet=marker == "-")
        return y - 5
    if re.match(r"\[\d+\]", block):
        return text_block(canvas, block, y, "sans", 8.8, 12.2) + 3
    return text_block(canvas, block, y, size=size, leading=leading)


def paginate(source, appendix=False):
    """Group blocks into pages by measuring them on a scratch canvas. A heading stays with what follows it."""
    blocks = [b.strip() for b in re.sub(r"<!--.*?-->", "", source).strip().split("\n\n") if b.strip()]
    groups, scratch = [], Canvas(BytesIO(), pagesize=A4)
    for block in blocks:
        if groups and groups[-1][-1].startswith("#"):
            groups[-1].append(block)
        else:
            groups.append([block])
    pages, y = [[]], TOP
    for group in groups:
        after = y
        for block in group:
            after = draw_block(scratch, block, after, after == TOP, appendix)
        if after < BOTTOM and pages[-1]:
            pages.append([])
            after = TOP
            for block in group:
                after = draw_block(scratch, block, after, after == TOP, appendix)
        if after < BOTTOM:
            raise ValueError(f"A block does not fit on one page: {group[0][:60]}")
        pages[-1].extend(group)
        y = after
    return pages


def frame(canvas, page, count):
    canvas.setFont("head", 9)
    canvas.setFillColor(colors.HexColor(TEAL))
    canvas.drawString(LEFT, HEIGHT - 40, "TELOS I    /    ROBOT NAVIGATION")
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


def render(canvas, blocks, page, count, appendix):
    frame(canvas, page, count)
    y = TOP
    for block in blocks:
        y = draw_block(canvas, block, y, y == TOP, appendix)
    canvas.showPage()


def main():
    for alias, face in FONTS.items():
        font_path = Path(get_data_path()) / "fonts" / "ttf" / f"{face}.ttf"
        pdfmetrics.registerFont(TTFont(alias, str(font_path)))
    source = (HERE / "paper.md").read_text(encoding="utf-8")
    paper = paginate(source)
    extra = paginate((HERE / "appendix.md").read_text(encoding="utf-8"), appendix=True)
    canvas = Canvas(str(HERE / "paper.pdf"), pagesize=A4, invariant=True)
    canvas.setTitle(source.splitlines()[0][2:])
    canvas.setAuthor("Rezo Darsavelidze")
    canvas.setSubject("Simulation study of skill discovery, transfer and navigation")
    for index, blocks in enumerate(paper + extra, 1):
        if index in (1, len(paper) + 1):
            name = "Paper" if index == 1 else "Technical appendix"
            canvas.bookmarkPage(name)
            canvas.addOutlineEntry(name, name)
        render(canvas, blocks, index, len(paper) + len(extra), index > len(paper))
    canvas.save()
    print(f"{len(paper)} pages and a {len(extra)}-page appendix")


if __name__ == "__main__":
    main()
