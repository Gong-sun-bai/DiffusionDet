#!/usr/bin/env python3
"""将当前Markdown导出为紧凑Word；仅在内存中修复编辑器转义的公式。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import html
from PIL import Image

HERE = Path(__file__).resolve().parent
MATH_FONT = "DejaVu Math TeX Gyre"
CJK_FONT = "Noto Serif CJK SC"
LATIN_FONT = "Liberation Serif"


def element(tag, value=None):
    e = OxmlElement(tag)
    if value is not None:
        e.set(qn("m:val"), str(value))
    return e


def math_run(text, upright=False):
    run = element("m:r")
    props = element("m:rPr")
    props.append(element("m:sty", "p" if upright else "i"))
    run.append(props)
    word_props = element("w:rPr")
    fonts = element("w:rFonts")
    for key in ["ascii", "hAnsi", "eastAsia", "cs"]:
        fonts.set(qn("w:" + key), MATH_FONT)
    word_props.append(fonts)
    run.append(word_props)
    t = element("m:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    run.append(t)
    return run


def content(tag, children):
    node = element(tag)
    for child in children:
        node.append(child)
    return node


def sub(base, index):
    return content("m:sSub", [content("m:e", base), content("m:sub", [math_run(index)])])


def radical(children):
    props = content("m:radPr", [element("m:degHide", "1")])
    return content("m:rad", [props, element("m:deg"), content("m:e", children)])


def bar_alpha():
    bar = content("m:bar", [content("m:barPr", [element("m:pos", "top")]),
                            content("m:e", [math_run("α")])])
    return sub([bar], "t")


def formula(kind):
    if kind == "diffusion":
        children = [sub([math_run("x")], "t"), math_run(" = ", True), radical([bar_alpha()]),
                    sub([math_run("x")], "0"), math_run(" + ", True),
                    radical([math_run("1 − ", True), bar_alpha()]), math_run("ε"),
                    math_run(",    ", True), math_run("ε"), math_run(" ∼ ", True),
                    math_run("𝒩"), math_run("(0, I).", True)]
    elif kind == "sharing":
        children = [math_run("("), sub([math_run("F")], "k"), math_run(", "),
                    sub([math_run("b")], "k"), math_run(") = ", True),
                    sub([math_run("h")], "θ"), math_run("("), sub([math_run("P")], "2:5"),
                    math_run(", "), sub([math_run("F")], "k−1"), math_run(", "),
                    sub([math_run("b")], "k−1"), math_run(", t),    k = 1, …, 6.")]
    elif kind == "confidence":
        power = content("m:sSup", [content("m:e", [math_run("0.05", True)]),
                                   content("m:sup", [math_run("1/4950", True)])])
        children = [sub([math_run("U")], "95"), math_run(" = 1 − ", True), power,
                    math_run(" = 0.0006050153.", True)]
    elif kind == "time":
        children = [math_run("t"), math_run(" ∈ [0, 999]", True)]
    elif kind == "x0":
        children = [sub([math_run("x")], "0")]
    else:
        children = [math_run("θ" if kind == "theta" else "k")]
    return content("m:oMath", children)


def normalize_math(source):
    audit = []
    blocks = {}
    def replace_block(match):
        raw = match.group(1).strip()
        clean = raw.replace(r"\_", "_")
        if "sqrt" in clean:
            kind = "diffusion"
            clean = clean.replace(r"},\epsilon", r"}\,\epsilon")
        elif "h_" in clean:
            kind = "sharing"
        elif "0.0006050153" in clean:
            kind = "confidence"
        else:
            raise ValueError("未识别的公式，不能作为普通文本直接导出：" + raw)
        token = f"MATHBLOCK{len(blocks)}TOKEN"
        blocks[token] = kind
        audit.append({"kind": kind, "source": raw, "normalized_latex": clean})
        return token + "\n"
    source = re.sub(r"(?ms)^\\\[\s*\n(.*?)^\s*(?:\\)?\]\s*$", replace_block, source)
    inline = {}
    replacements = [(r"(t\in\[0,999])", "time"), (r"\(t\in[0,999]\)", "time"),
                    (r"(x\_0)", "x0"), (r"\(x_0\)", "x0"),
                    (r"(\theta)", "theta"), (r"\(\theta\)", "theta"),
                    ("(k)", "stage"), (r"\(k\)", "stage")]
    for pattern, kind in replacements:
        if pattern in source:
            token = f"MATHINLINE{len(inline)}TOKEN"
            inline[token] = kind
            source = source.replace(pattern, token)
    source = re.sub(r"\\\n", "  \n", source)
    assert len(blocks) == 3, "需要复查当前报告中的显示公式数量"
    return source, blocks, inline, audit


def set_font(style, size, bold=False):
    style.font.name = LATIN_FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    props = style.element.get_or_add_rPr()
    fonts = props.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        props.append(fonts)
    fonts.set(qn("w:eastAsia"), CJK_FONT)
    fonts.set(qn("w:ascii"), LATIN_FONT)
    fonts.set(qn("w:hAnsi"), LATIN_FONT)


class Exporter:
    def __init__(self, source, body_size):
        self.source = source
        self.document = Document()
        self.body_size = body_size
        self.images = []
        self.tables = 0
        self.anchors = {}
        section = self.document.sections[0]
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.top_margin, section.bottom_margin = Cm(1.35), Cm(1.35)
        section.left_margin, section.right_margin = Cm(1.6), Cm(1.6)
        section.header_distance = section.footer_distance = Cm(0.55)
        styles = self.document.styles
        for name in ["Normal", "Body Text", "List Bullet", "List Number", "Quote"]:
            set_font(styles[name], body_size)
            fmt = styles[name].paragraph_format
            fmt.space_before, fmt.space_after = Pt(0), Pt(3)
            fmt.line_spacing = 1.1
            fmt.widow_control = True
        for level, size in [(1, 13.5), (2, 11.0), (3, 10.0)]:
            style = styles[f"Heading {level}"]
            set_font(style, size, True)
            style.font.color.rgb = RGBColor.from_string("203B54")
            style.paragraph_format.space_before = Pt(8 if level < 3 else 5)
            style.paragraph_format.space_after = Pt(3)
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.keep_together = True
        set_font(styles["Title"], 17, True)
        styles["Title"].font.color.rgb = RGBColor.from_string("203B54")
        styles["Title"].paragraph_format.space_after = Pt(7)
        set_font(styles["Caption"], 8)
        styles["Caption"].font.color.rgb = RGBColor.from_string("526170")
        styles["Caption"].paragraph_format.space_before = Pt(0)
        styles["Caption"].paragraph_format.space_after = Pt(4)
        styles["Caption"].paragraph_format.line_spacing = 1.0
        styles["Caption"].paragraph_format.keep_together = True
        math_props = self.document.settings.element.find(qn("m:mathPr"))
        if math_props is None:
            math_props = element("m:mathPr")
            self.document.settings.element.append(math_props)
        math_font = math_props.find(qn("m:mathFont"))
        if math_font is None:
            math_font = element("m:mathFont")
            math_props.append(math_font)
        math_font.set(qn("m:val"), MATH_FONT)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)
        footer.paragraph_format.space_after = Pt(0)
        self.document.core_properties.title = "轻量化 DiffusionDet 在 LPI 雷达信号检测上的阶段进展"
        self.document.core_properties.subject = "由当前Markdown导出的紧凑版"
        self.document.core_properties.author = ""
        self.document.core_properties.last_modified_by = ""

    def append_text(self, paragraph, text, bold=False, italic=False, code=False):
        # HTML标签间的排版换行应按空格折叠，只有显式br才转为Word换行。
        text = re.sub(r"\s*\n\s*", " ", text or "")
        for part in re.split(r"(MATHINLINE\d+TOKEN)", text):
            if part in self.inline:
                paragraph._p.append(formula(self.inline[part]))
            elif part:
                run = paragraph.add_run(part)
                run.bold, run.italic = bold, italic
                if code:
                    run.font.name = "Liberation Mono"
                    run.font.size = Pt(self.body_size - 0.5)

    def inline_nodes(self, paragraph, node, bold=False, italic=False, code=False):
        self.append_text(paragraph, node.text, bold, italic, code)
        for child in node:
            if child.tag == "br":
                paragraph.add_run().add_break()
            elif child.tag == "a" and child.get("href", "").startswith("#"):
                text = "".join(child.itertext())
                anchor = self.anchors.get(child.get("href")[1:])
                if anchor:
                    link = OxmlElement("w:hyperlink")
                    link.set(qn("w:anchor"), anchor)
                    run = OxmlElement("w:r")
                    props = OxmlElement("w:rPr")
                    color = OxmlElement("w:color")
                    color.set(qn("w:val"), "356184")
                    props.append(color)
                    run.append(props)
                    value = OxmlElement("w:t")
                    value.text = text
                    run.append(value)
                    link.append(run)
                    paragraph._p.append(link)
                else:
                    self.append_text(paragraph, text, bold, italic, code)
            else:
                self.inline_nodes(paragraph, child, bold or child.tag in ["strong", "b"],
                                  italic or child.tag in ["em", "i"], code or child.tag == "code")
            self.append_text(paragraph, child.tail, bold, italic, code)

    def image(self, node):
        image = node.find("img")
        path = (self.source.parent / image.get("src")).resolve()
        with Image.open(path) as picture:
            width, height = picture.size
        # 高图不占满整页；图中文字在A4下仍可辨认。
        max_width = 17.8
        max_height = 15.5 if "04_" in path.name else 9.2
        if path.name.startswith(("06_", "08_")):
            max_width = 13.8
        target_width = min(max_width, max_height * width / height)
        p = self.document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.keep_together = True
        shape = p.add_run().add_picture(str(path), width=Cm(target_width))
        shape._inline.docPr.set("descr", image.get("alt", ""))
        self.images.append({"path": str(path.relative_to(self.source.parent)), "width_cm": round(target_width, 2)})

    def table(self, node):
        rows = node.xpath("./thead/tr|./tbody/tr|./tr")
        columns = len(rows[0])
        table = self.document.add_table(rows=0, cols=columns)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        # 以数据形状决定列宽，避免长标签和数值的异常断行。
        header = ["".join(c.itertext()) for c in rows[0]]
        if columns == 8:
            ratios = [1.55, 1.3, 1, 1, 1, 1, 1.25, 1.1]
        elif columns == 7:
            ratios = [1.45, 0.65, 1.1, 1.1, 1.1, 1.9, 1.1]
        elif columns == 6 and "实际优化器" in header:
            ratios = [1.3, 0.6, 0.9, 1.7, 2.1, 1.0]
        elif columns == 5:
            ratios = [1.2, 2.4, 1.2, 1.6, 1.7]
        elif columns == 4:
            ratios = [2.2, 0.8, 2.6, 1.7]
        elif columns == 3 and header[0] == "指标":
            ratios = [1.3, 3.2, 2.0]
        elif columns == 3:
            ratios = [1, 1, 1.25]
        elif columns == 2:
            ratios = [1.3, 3.0]
        else:
            ratios = [1] * columns
        widths = [17.8 * ratio / sum(ratios) for ratio in ratios]
        for col, width in zip(table.columns, widths):
            col.width = Cm(width)
        for ri, row in enumerate(rows):
            cells = table.add_row().cells
            for ci, (cell, source_cell) in enumerate(zip(cells, row)):
                cell.width = Cm(widths[ci])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p = cell.paragraphs[0]
                self.inline_nodes(p, source_cell, bold=ri == 0)
                if "right" in source_cell.get("style", ""):
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1.2)
                p.paragraph_format.line_spacing = 1.0
                # 本报告的表均较短，整表保持同页，避免仅一行落到次页。
                p.paragraph_format.keep_with_next = ri < len(rows) - 1
                for run in p.runs:
                    run.font.size = Pt(8.2 if columns >= 6 else 8.5)
                props = cell._tc.get_or_add_tcPr()
                margins = OxmlElement("w:tcMar")
                for side, amount in [("top", 40), ("bottom", 40), ("left", 55), ("right", 55)]:
                    value = OxmlElement("w:" + side)
                    value.set(qn("w:w"), str(amount))
                    value.set(qn("w:type"), "dxa")
                    margins.append(value)
                props.append(margins)
                if ri == 0 or ri % 2 == 0:
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"), "E6EEF5" if ri == 0 else "F6F8FA")
                    props.append(shade)
            row_props = table.rows[-1]._tr.get_or_add_trPr()
            row_props.append(OxmlElement("w:cantSplit"))
            if ri == 0:
                row_props.append(OxmlElement("w:tblHeader"))
        borders = OxmlElement("w:tblBorders")
        for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
            border = OxmlElement("w:" + side)
            border.set(qn("w:val"), "single")
            border.set(qn("w:sz"), "3")
            border.set(qn("w:color"), "CBD5DE")
            borders.append(border)
        table._tbl.tblPr.append(borders)
        spacer = self.document.add_paragraph()
        spacer.paragraph_format.space_after = Pt(1)
        spacer.paragraph_format.line_spacing = Pt(2)
        self.tables += 1

    def export(self, output):
        raw = self.source.read_text()
        source_hash = hashlib.sha256(raw.encode()).hexdigest()
        text, self.blocks, self.inline, repairs = normalize_math(raw)
        renderer = "/home/troy/anaconda3/envs/Difdet/bin/python"
        process = subprocess.run([renderer, "-c", "import markdown,sys; print(markdown.markdown(sys.stdin.read(), extensions=['tables','sane_lists']))"],
                                 input=text, text=True, capture_output=True, check=True)
        root = html.fragment_fromstring(process.stdout, create_parent="div")
        for index, heading in enumerate(root.xpath("./h1|./h2|./h3|./h4")):
            slug = re.sub(r"[^\w\- ]", "", "".join(heading.itertext()).lower()).replace(" ", "-")
            self.anchors[slug] = f"heading_{index}"
        heading_index = 0
        for node in root:
            tag = node.tag
            plain = "".join(node.itertext()).strip()
            if tag in ["h1", "h2", "h3", "h4"]:
                p = self.document.add_paragraph(style="Title" if tag == "h1" else f"Heading {min(int(tag[1])-1, 3)}")
                self.inline_nodes(p, node)
                start = OxmlElement("w:bookmarkStart")
                start.set(qn("w:id"), str(heading_index))
                start.set(qn("w:name"), f"heading_{heading_index}")
                end = OxmlElement("w:bookmarkEnd")
                end.set(qn("w:id"), str(heading_index))
                p._p.insert(1 if p._p.pPr is not None else 0, start)
                p._p.append(end)
                heading_index += 1
            elif tag == "table":
                self.table(node)
            elif tag == "p" and node.find("img") is not None:
                self.image(node)
            elif tag == "p" and plain in self.blocks:
                p = self.document.add_paragraph()
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_together = True
                math_para = element("m:oMathPara")
                math_para.append(content("m:oMathParaPr", [element("m:jc", "center")]))
                math_para.append(formula(self.blocks[plain]))
                p._p.append(math_para)
            elif tag in ["ul", "ol"]:
                for item in node:
                    p = self.document.add_paragraph(style="List Bullet" if tag == "ul" else "List Number")
                    self.inline_nodes(p, item)
            elif tag == "blockquote":
                p = self.document.add_paragraph()
                self.inline_nodes(p, node)
                p.paragraph_format.space_after = Pt(5)
                for run in p.runs:
                    run.font.size = Pt(8.5)
                    run.font.color.rgb = RGBColor.from_string("526170")
            elif tag == "p" and plain:
                caption = node.find("em") is not None and plain.startswith(("图", "表中"))
                p = self.document.add_paragraph(style="Caption" if caption else "Normal")
                self.inline_nodes(p, node)
        self.document.save(output)
        assert hashlib.sha256(self.source.read_bytes()).hexdigest() == source_hash, "Markdown在导出期间发生变化，请重新导出"
        return {"source": self.source.name, "source_sha256": source_hash,
                "output": output.name, "body_font_pt": self.body_size, "table_font_pt": "8.2–8.5",
                "display_equations": len(self.blocks), "inline_equation_types": len(self.inline),
                "embedded_images": self.images, "tables": self.tables,
                "formula_repairs_in_export_only": repairs,
                "source_markdown_unchanged": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-size", type=float, default=9.5)
    args = parser.parse_args()
    result = Exporter(HERE / "项目报告.md", args.font_size).export(HERE / "项目报告.docx")
    (HERE / "word_export.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "embedded_images"}, ensure_ascii=False, indent=2))
