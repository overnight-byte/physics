"""
Build the paper strictly following the College Physics (《大学物理》) official journal template:
  - Margins: Top/Bottom 2.20 cm, Left/Right 2.00 cm; 2-column spacing 0.69 cm
  - Title (<=20 chars): 小二黑体 (18 pt); Authors: 小四仿宋 (12 pt); Affiliation: 六号宋体 (7.5 pt)
  - Abstract (~200 chars, 3rd person, no formulas/figures/citations) & Keywords: 小五黑体 + 小五宋体 (9 pt)
  - Introduction: NO heading ("引言" omitted); Body: 五号宋体 (10.5 pt) + Times New Roman, 1.5x spacing, solid dot period
  - H1: 小四黑体 (12 pt, 2 lines); H2: 五号黑体 (10.5 pt)
  - Equations: OMML centered, right-aligned (1)-(5), upright pi/operators, bold-italic vectors
  - Figures (<=16 cm wide): white background, bottom-x/left-y axes only, sub-labels outside plots, 小五宋体 caption
  - Table (<=16 cm wide): three-line table, 小五黑体 title above, 小五宋体 body
  - References: 小四黑体 "参考文献：" + 小五宋体, max 3 authors + et al., sentence-case titles
  - English end block: 小三加粗 (15 pt) title, 小四 (12 pt) authors, 小五 (9 pt) affiliation, 五号 (10.5 pt) Abstract & Key words
"""
import os
import re
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(PAPER_DIR))
FIG_DIR = os.path.join(PAPER_DIR, "figures")
OUT_DOCX = os.path.join(ROOT_DIR, "基于物理引导机器学习的白光光弹性载荷反演与适用边界探究.docx")

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
MATH_OPS_RE = re.compile(r"([⊥∥∂∇∝≥≤∈±−≈×π])")


def m_var(text, sz_hp=21, bold=False):
    sty = "bi" if bold else "i"
    b_tag = "<w:b/>" if bold else ""
    return (
        f'<m:r><m:rPr><m:sty m:val="{sty}"/></m:rPr>'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>{b_tag}<w:sz w:val="{sz_hp}"/></w:rPr>'
        f'<m:t>{text}</m:t></m:r>'
    )


def m_bvar(text, sz_hp=21):
    return m_var(text, sz_hp=sz_hp, bold=True)


def m_txt(text, sz_hp=21, bold=False):
    b_tag = "<w:b/>" if bold else ""
    return (
        f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:eastAsia="宋体"/>{b_tag}<w:sz w:val="{sz_hp}"/></w:rPr>'
        f'<m:t xml:space="preserve">{text}</m:t></m:r>'
    )


def m_op(text, sz_hp=21):
    return m_txt(f" {text} ", sz_hp=sz_hp)


def m_frac(num, den):
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def m_sub(base, sub):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def m_sup(base, sup):
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def m_rad(inner):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{inner}</m:e></m:rad>'


def m_acc(base, chr_val="\u0304"):
    return f'<m:acc><m:accPr><m:chr m:val="{chr_val}"/></m:accPr><m:e>{base}</m:e></m:acc>'


def build_omath_el(inner_xml):
    return parse_xml(f'<m:oMath xmlns:m="{M_NS}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{inner_xml}</m:oMath>')


def build_inline_omath_xml(key, sz_hp=21, bold=False):
    kbar = m_acc(m_var("k", sz_hp, bold=bold))
    if key == "kbar":
        return kbar
    if key == "kflank":
        return m_sub(kbar, m_txt("flank", sz_hp, bold=bold))
    if key == "kbar_eq":
        return (
            kbar + m_op("=", sz_hp)
            + m_txt("RMS(∇", sz_hp) + m_sub(m_var("c", sz_hp), m_txt("AC", sz_hp)) + m_txt(")/RMS(", sz_hp)
            + m_sub(m_var("c", sz_hp), m_txt("AC", sz_hp)) + m_txt(")", sz_hp)
        )
    if key == "sqrt_g2":
        return m_rad(m_txt("⟨", sz_hp) + m_sup(m_var("G", sz_hp), m_txt("2", sz_hp)) + m_txt("⟩", sz_hp))
    if key == "g2_def":
        return (
            m_sup(m_var("G", sz_hp), m_txt("2", sz_hp)) + m_op("=", sz_hp)
            + m_txt("⟨|∇", sz_hp) + m_var("I", sz_hp) + m_sup(m_txt("|", sz_hp), m_txt("2", sz_hp)) + m_txt("⟩", sz_hp)
        )
    raise ValueError(f"Unknown inline omath key: {key}")


def apply_section_geometry(sec, num_cols=2):
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.20)
    sec.bottom_margin = Cm(2.20)
    sec.left_margin = Cm(2.00)
    sec.right_margin = Cm(2.00)
    sec.header_distance = Cm(1.20)
    sec.footer_distance = Cm(1.20)

    sectPr = sec._sectPr
    for old in sectPr.findall(qn("w:cols")):
        sectPr.remove(old)
    if num_cols == 2:
        # Exact 0.69 cm column spacing = 391 dxa (College Physics template)
        sectPr.append(parse_xml(f'<w:cols {nsdecls("w")} w:num="2" w:space="391" w:equalWidth="1"/>'))
    else:
        sectPr.append(parse_xml(f'<w:cols {nsdecls("w")} w:num="1"/>'))


def switch_columns(doc, num_cols):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    apply_section_geometry(sec, num_cols=num_cols)
    sec.footer.is_linked_to_previous = True
    sec.header.is_linked_to_previous = True
    return sec


def set_run_font(run, cn="宋体", en="Times New Roman", size_pt=10.5, bold=False, italic=False, color=None):
    run.font.name = en
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    rFonts.set(qn("w:cs"), en)


def _add_plain_with_math_ops(p, text, cn, en, size_pt, bold=False, italic=False, color=None, sup=False, sub=False):
    for part in MATH_OPS_RE.split(text):
        if not part:
            continue
        r = p.add_run(part)
        if MATH_OPS_RE.fullmatch(part):
            set_run_font(r, cn="Cambria Math", en="Cambria Math", size_pt=size_pt, bold=bold, italic=False, color=color)
        else:
            set_run_font(r, cn=cn, en=en, size_pt=size_pt, bold=bold, italic=italic, color=color)
        if sup:
            r.font.superscript = True
        if sub:
            r.font.subscript = True


def _emit_inline(p, text, cn, en, size_pt, bold=False, italic=False, color=None):
    token_re = re.compile(r"(\{\{[a-z0-9_]+\}\}|\^\{[^}]+\}|_\{[^}]+\}|\*[^*]+\*)")
    sz_hp = int(round(size_pt * 2))
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            _add_plain_with_math_ops(p, text[pos:m.start()], cn, en, size_pt, bold=bold, italic=italic, color=color)
        tok = m.group(0)
        if tok.startswith("{{"):
            p._p.append(build_omath_el(build_inline_omath_xml(tok[2:-2], sz_hp=sz_hp, bold=bold)))
        elif tok.startswith("^{"):
            _add_plain_with_math_ops(p, tok[2:-1], cn, en, size_pt, bold=bold, italic=italic, color=color, sup=True)
        elif tok.startswith("_{"):
            _add_plain_with_math_ops(p, tok[2:-1], cn, en, size_pt, bold=bold, italic=italic, color=color, sub=True)
        elif tok.startswith("*"):
            _add_plain_with_math_ops(p, tok[1:-1], cn, en, size_pt, bold=bold, italic=True, color=color)
        pos = m.end()
    if pos < len(text):
        _add_plain_with_math_ops(p, text[pos:], cn, en, size_pt, bold=bold, italic=italic, color=color)


def add_rich_text(p, text, cn="宋体", en="Times New Roman", size_pt=10.5, base_bold=False, base_italic=False, color=None):
    for seg in re.split(r"(\*\*.*?\*\*)", text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**") and len(seg) > 4:
            _emit_inline(p, seg[2:-2], cn, en, size_pt, bold=True, italic=base_italic, color=color)
        else:
            _emit_inline(p, seg, cn, en, size_pt, bold=base_bold, italic=base_italic, color=color)


def add_body_p(doc, text, indent=True, space_after=0.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.first_line_indent = Pt(21) if indent else Pt(0)  # 2 Chinese chars at 五号 (10.5 pt)
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    add_rich_text(p, text, cn="宋体", en="Times New Roman", size_pt=10.5)
    return p


def add_h1(doc, text):
    # 小四黑体 (12 pt) 占两行
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(9.0)
    pf.space_after = Pt(6.0)
    pf.line_spacing = 1.5
    pf.keep_with_next = True
    set_run_font(p.add_run(text), cn="黑体", en="Times New Roman", size_pt=12.0, bold=False)
    return p


def add_h2(doc, text):
    # 五号黑体 (10.5 pt)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(4.5)
    pf.space_after = Pt(2.5)
    pf.line_spacing = 1.5
    pf.keep_with_next = True
    add_rich_text(p, text, cn="黑体", en="Times New Roman", size_pt=10.5, base_bold=False)
    return p


def add_single_col_equation(doc, omath_inner_xml, eq_num):
    # Column width = (17.00 - 0.69) / 2 = 8.155 cm
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))
    tblPr.append(parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        '<w:top w:w="30" w:type="dxa"/><w:bottom w:w="30" w:type="dxa"/>'
        '<w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/>'
        '</w:tblCellMar>'
    ))
    row = tbl.rows[0]
    row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for idx, w in enumerate([Cm(0.35), Cm(6.95), Cm(0.85)]):
        row.cells[idx].width = w
        row.cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_eq = row.cells[1].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(2.0); p_eq.paragraph_format.space_after = Pt(2.0)
    p_eq._p.append(build_omath_el(omath_inner_xml))

    p_num = row.cells[2].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(2.0); p_num.paragraph_format.space_after = Pt(2.0)
    set_run_font(p_num.add_run(f"({eq_num})"), cn="宋体", en="Times New Roman", size_pt=10.5)


def add_figure_inline(doc, img_filename, caption_text, width_cm=15.6, space_before=5.0, space_after=6.0):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(space_before)
    p_img.paragraph_format.space_after = Pt(2.5)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(os.path.join(FIG_DIR, img_filename), width=Cm(width_cm))

    # 图题：小五宋体 (9 pt), 居中
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(space_after)
    p_cap.paragraph_format.line_spacing = 1.25
    add_rich_text(p_cap, caption_text, cn="宋体", en="Times New Roman", size_pt=9.0)


def add_three_line_table(doc, caption, headers, rows, col_widths_cm, note_text=None, space_before=6.0, space_after=6.0):
    # 表名：小五黑体 (9 pt), 居中
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(space_before)
    p_cap.paragraph_format.space_after = Pt(3.0)
    p_cap.paragraph_format.line_spacing = 1.2
    p_cap.paragraph_format.keep_with_next = True
    add_rich_text(p_cap, caption, cn="黑体", en="Times New Roman", size_pt=9.0, base_bold=False)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))
    tblPr.append(parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        '<w:top w:w="36" w:type="dxa"/><w:bottom w:w="36" w:type="dxa"/>'
        '<w:left w:w="45" w:type="dxa"/><w:right w:w="45" w:type="dxa"/>'
        '</w:tblCellMar>'
    ))

    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell._tc.get_or_add_tcPr().append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="5" w:space="0" w:color="000000"/></w:tcBorders>'
        ))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1.0); p.paragraph_format.space_after = Pt(1.0)
        p.paragraph_format.line_spacing = 1.15; p.paragraph_format.keep_with_next = True
        add_rich_text(p, h_text, cn="宋体", en="Times New Roman", size_pt=9.0, base_bold=False)

    for r_idx, r_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_last = (r_idx == len(rows) - 1)
        for c_idx, val in enumerate(r_data):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1.0); p.paragraph_format.space_after = Pt(1.0)
            p.paragraph_format.line_spacing = 1.15
            if not is_last:
                p.paragraph_format.keep_with_next = True
            add_rich_text(p, str(val), cn="宋体", en="Times New Roman", size_pt=9.0)

    if note_text:
        p_n = doc.add_paragraph()
        p_n.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_n.paragraph_format.left_indent = Cm(0.55)
        p_n.paragraph_format.space_before = Pt(2.0); p_n.paragraph_format.space_after = Pt(space_after)
        p_n.paragraph_format.line_spacing = 1.2
        add_rich_text(p_n, note_text, cn="宋体", en="Times New Roman", size_pt=8.0)


def add_page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run_font(run, cn="宋体", en="Times New Roman", size_pt=9.0)
    run._r.extend([
        parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'),
        parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'),
        parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'),
        parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'),
    ])


def add_thin_divider(doc, space_before=6.0, space_after=6.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 0.25
    p._p.get_or_add_pPr().append(parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="888888"/></w:pBdr>'
    ))


def build_paper():
    doc = Document()
    doc.settings.element.append(parse_xml(f'<w:doNotCompressPictures {nsdecls("w")}/>'))

    sec0 = doc.sections[0]
    apply_section_geometry(sec0, num_cols=1)
    add_page_number_footer(sec0)

    # 论文题目：20字以内，小二黑体 (18 pt)，居中
    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_before = Pt(4); p_t.paragraph_format.space_after = Pt(8)
    p_t.paragraph_format.line_spacing = 1.25
    set_run_font(p_t.add_run("白光光弹性载荷反演的物理引导机器学习探究"), cn="黑体", en="Times New Roman", size_pt=18.0, bold=False)

    # 作者：小四仿宋 (12 pt)，居中
    p_a = doc.add_paragraph()
    p_a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_a.paragraph_format.space_before = Pt(0); p_a.paragraph_format.space_after = Pt(4)
    add_rich_text(p_a, "陈泽汶^{1}，信林志^{1}，吴永祺^{1}，皮明涛^{1}，宋飞^{2}", cn="仿宋", en="Times New Roman", size_pt=12.0)

    # 单位：六号宋体 (7.5 pt)，居中
    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_before = Pt(0); p_aff.paragraph_format.space_after = Pt(10)
    add_rich_text(p_aff, "(1. 清华大学 为先书院，北京 100084；2. 清华大学 物理系，北京 100084)",
                  cn="宋体", en="Times New Roman", size_pt=7.5)

    # 摘要：小五黑体 + 小五宋体 (9 pt)，~200字，第三人称，不引用文献/图表/公式
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.first_line_indent = Pt(18)  # 2 chars at 小五 (9 pt)
    p_abs.paragraph_format.line_spacing = 1.35
    p_abs.paragraph_format.space_before = Pt(0); p_abs.paragraph_format.space_after = Pt(4)
    set_run_font(p_abs.add_run("摘要："), cn="黑体", en="Times New Roman", size_pt=9.0, bold=False)
    add_rich_text(
        p_abs,
        "针对白光光弹性载荷反演中光照波动与高阶洗白引起的梯度反转及模型退化问题，提出一种振幅归一化条纹频率特征，同时消除背光亮度与对比度衰减的影响．在公开多试样数据集与实验室高阶洗白圆盘上，对比了原始颜色线性回归、物理引导岭回归、梯度提升决策树与二维卷积神经网络的适用边界．结果表明：训练量程内二维卷积神经网络精度最高，单试样与九类联合误差为 0.31% 与 1.08%；超量程外推与未知多孔泛化中，物理引导岭回归表现最优，外推误差降低 64.9%，未知几何误差为 9.07%．在实验室洗白圆盘上，侧翼归一化条纹频率与载荷线性相关达 0.9971，留一误差为 2.13%，对模拟光照扰动稳定；结合公开集预训练模型与两点定标，跨设备误差为 2.24%．",
        cn="宋体", en="Times New Roman", size_pt=9.0
    )

    # 关键词：小五黑体 + 小五宋体 (9 pt)，3~5个
    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_kw.paragraph_format.first_line_indent = Pt(18)
    p_kw.paragraph_format.line_spacing = 1.35
    p_kw.paragraph_format.space_before = Pt(0); p_kw.paragraph_format.space_after = Pt(4)
    set_run_font(p_kw.add_run("关键词："), cn="黑体", en="Times New Roman", size_pt=9.0, bold=False)
    add_rich_text(p_kw, "光弹性法；机器学习；白光洗白；条纹频率；载荷反演", cn="宋体", en="Times New Roman", size_pt=9.0)

    # 中图分类号与文献标识码：小五黑体 + 小五宋体 (9 pt)
    p_clc = doc.add_paragraph()
    p_clc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_clc.paragraph_format.first_line_indent = Pt(18)
    p_clc.paragraph_format.line_spacing = 1.35
    p_clc.paragraph_format.space_before = Pt(0); p_clc.paragraph_format.space_after = Pt(8)
    set_run_font(p_clc.add_run("中图分类号："), cn="黑体", en="Times New Roman", size_pt=9.0, bold=False)
    set_run_font(p_clc.add_run("O348.1　　　"), cn="宋体", en="Times New Roman", size_pt=9.0, bold=False)
    set_run_font(p_clc.add_run("文献标识码："), cn="黑体", en="Times New Roman", size_pt=9.0, bold=False)
    set_run_font(p_clc.add_run("A"), cn="宋体", en="Times New Roman", size_pt=9.0, bold=False)

    # 正文开始：双栏，引言不写标题！
    switch_columns(doc, num_cols=2)

    add_body_p(
        doc,
        "透明双折射材料受力后会产生暂态光学各向异性，置于偏振光场中即可呈现与内部应力分布对应的彩色干涉条纹^{[1-4]}．外加载荷越大，条纹级数越高、排布越密集．传统定量测力依赖单色相移装置或人工逐级数条纹^{[2]}，操作较为繁琐．近年来，研究者尝试将单帧彩色光弹图像直接输入卷积神经网络 PhotoelastNet^{[8]}，或采用颗粒力学中常用的像素强度梯度平方法 {{g2_def}}^{[6,7]}，以实现免人工判级的自动测力．"
    )
    add_body_p(
        doc,
        "然而，在常规白光照明与普通彩色相机成像条件下，纯数据驱动方法存在两类突出的物理限制．一方面，原始像素亮度与颜色统计量直接正比于光源强度，背光略微变暗或混入环境杂散光都会引起预测结果大幅偏离．另一方面，白光包含连续宽光谱，当条纹级数超过 4 级后，不同波长的明暗条纹错位抵消，画面对比度急剧下降并趋于灰白^{[5]}，这一现象称为白光洗白．洗白效应不仅会使传统像素梯度随外载反向下降，还会放大黑盒模型在超量程外推与跨试样泛化中的失效风险．"
    )
    add_body_p(
        doc,
        "为此，本文从基础光弹性物理出发，构造了对光源亮度与洗白衰减均不敏感的振幅归一化条纹频率 {{kbar}}．在此基础上，本文在公开多试样数据集与实验室高阶洗白圆盘实测数据上，系统比较了四类典型机器学习模型在量程内插、超量程外推、未知几何泛化及光度扰动下的表现，从而清晰界定各类方法的适用边界．"
    )

    # 1 物理原理与机器学习方法
    add_h1(doc, "1　物理原理与机器学习方法")
    add_h2(doc, "1.1　白光洗白与振幅归一化条纹频率")
    add_body_p(doc, "设透明试样厚度为 *t*，材料条纹值为 *f*_{σ}．采用图 1(a) 所示圆偏振光路消去等倾线干扰后，试样主应力差 *σ*_{1} − *σ*_{2} 对应的等差条纹级数 *N*，以及单色光在暗场 *P* ⊥ *A* 与明场 *P* ∥ *A* 下的出射光强满足^{[1,2]}：")
    add_single_col_equation(
        doc,
        m_var("N") + m_op("=") + m_frac(m_var("t"), m_sub(m_var("f"), m_var("σ")))
        + m_txt("\u2009(") + m_sub(m_var("σ"), m_txt("1")) + m_op("−") + m_sub(m_var("σ"), m_txt("2")) + m_txt(")"),
        1,
    )
    add_single_col_equation(
        doc,
        m_sub(m_var("I"), m_txt("暗")) + m_op("=") + m_sub(m_var("I"), m_txt("0")) + m_txt("\u2009")
        + m_sup(m_txt("sin"), m_txt("2")) + m_txt("(π") + m_var("N") + m_txt("),  ")
        + m_sub(m_var("I"), m_txt("明")) + m_op("=") + m_sub(m_var("I"), m_txt("0")) + m_txt("\u2009")
        + m_sup(m_txt("cos"), m_txt("2")) + m_txt("(π") + m_var("N") + m_txt(")"),
        2,
    )
    add_body_p(doc, "在线弹性范围内，试样全场的条纹级数 *N* 严格正比于外加载荷 *F*．在白光照明下，红、绿、蓝三通道各自接收一定带宽内的连续光谱．条纹级数低于 3 级时，三色干涉峰错开，彩色条纹清晰鲜艳；当级数升至 4 级以上后，通道内不同波长的明暗条纹相互抵消，光强振荡振幅 *A*(*N*) 迅速衰减并趋近于 0.5，如图 1(c) 所示^{[5]}．")
    add_body_p(doc, "为说明洗白对梯度法的影响，可将去直流后的局部条纹近似写为余弦波 *c*_{AC}(*x*) ≈ *A*(*I*_{0}, *N*)cos(*kx*)．其中振幅 *A* 同时受光源亮度 *I*_{0} 与洗白衰减影响，而条纹空间频率 *k* = 2π|∂*N*/∂*x*| 严格正比于外加载荷 *F*．对空间坐标求一阶导数可得：")
    add_single_col_equation(
        doc,
        m_frac(m_txt("∂") + m_sub(m_var("c"), m_txt("AC")), m_txt("∂") + m_var("x"))
        + m_op("≈") + m_txt("−") + m_var("A") + m_txt("(") + m_sub(m_var("I"), m_txt("0")) + m_txt(", ") + m_var("N") + m_txt(")\u2009")
        + m_var("k") + m_txt("\u2009sin(") + m_var("k") + m_var("x") + m_txt(")"),
        3,
    )
    add_body_p(doc, "由式 (3) 可见，未归一化梯度幅值正比于衰减振幅 *A* 与条纹频率 *k* 的乘积．在低阶区 *A* 基本不变，梯度随外载线性上升；一旦进入高阶洗白区，*A* 的下降速度超过 *k* 的上升速度，梯度幅值反而随外载增大而单调下降．图 1(d) 给出了径向受压实心圆盘的白光仿真结果，圆盘中心理论级数满足 *N*_{0} = 8*P*/(π*Df*_{σ})^{[1,3]}．可以看出，传统灰度强度梯度 {{sqrt_g2}} 与未归一化颜色梯度分别在中心级数为 3.5 与 5.0 处见顶翻转，此后高阶区与载荷呈强负相关，相关系数分别低至 −0.980 与 −0.992．")
    add_body_p(doc, "消除上述反转的关键在于将振幅 *A* 消去．取交流条纹空间梯度均方根 RMS 与条纹信号自身振幅均方根之比，即可定义振幅归一化条纹频率 {{kbar}}：")
    add_single_col_equation(
        doc,
        m_acc(m_var("k")) + m_op("=")
        + m_frac(
            m_txt("RMS(∇") + m_sub(m_var("c"), m_txt("AC")) + m_txt(")"),
            m_txt("RMS(") + m_sub(m_var("c"), m_txt("AC")) + m_txt(")"),
        )
        + m_op("∝") + m_var("F"),
        4,
    )
    add_body_p(doc, "式 (4) 在分子与分母中同时消去了乘性光源亮度 *I*_{0} 与白光洗白振幅 *A*(*N*)．采用红绿拮抗色差分 *c* = *R* − *G* 并作局部去直流处理后，加性环境杂散光也随之归零．同时，明场与暗场的交流波形仅差一负号，平方取均方根后二者完全等价．图 1(d) 的仿真结果表明，{{kbar}} 在中心级数 0~14 全程保持单调线性增长，相关系数达 +0.984；而在圆盘自由边界附近仍保持低阶清晰条纹的侧翼区，侧翼频率 {{kflank}} 在高阶区的相关性可达 +0.994．")

    switch_columns(doc, num_cols=1)
    add_figure_inline(
        doc,
        "fig1_physics_washout_kbar.png",
        "图 1　白光圆偏振光弹光路及高阶洗白机理仿真．(a) 圆偏振光路与反演流程；(b) 公开集 MultiPolar 与实验室实测圆盘代表性试样；(c) 白光 RGB 三通道干涉叠加与对比度衰减包络 *A*(*N*)；(d) 传统梯度与 {{kbar}} 随中心级数 *N*_{0} 的演化",
        width_cm=15.6, space_before=4.0, space_after=6.0,
    )
    switch_columns(doc, num_cols=2)

    add_h2(doc, "1.2　实验数据与对比模型")
    add_body_p(doc, "本文采用两套互补实验数据，典型试样如图 1(b) 所示．第一套为公开光弹性基准数据集 MultiPolar^{[9]}，涵盖中心圆孔方板 Exp 1、暗场与明场中心孔圆盘 Exp 2 与 Exp 3、明场实心圆盘 Exp 4 以及 5 种仿生多孔圆盘 Exp 5~Exp 9，原始共 6,480 帧．先根据相邻帧底噪阈值剔除首尾静止冗余帧，再按光学变化量抽取代表性锚点帧，最终筛选得到 719 帧有效加载样本，回归目标为有效加载区间内 0~100% 的无量纲载荷进度．第二套为实验室暗场白光光弹仪上采集的对压圆盘实测数据，采用普通彩色相机拍摄 9 帧阶梯加载图像，力传感器示数范围为 48~708 N．因初始夹持预紧力较大，最小载荷下圆盘中心已约达 4 级，满载时超过 7 级并显著发白，左右侧翼则始终保持 1~3 级清晰彩纹；对单帧图像采用百分位自适应阈值独立分割圆盘，并在侧翼区提取单标量 {{kflank}}．")
    add_body_p(doc, "实验系统比较了四类代表性回归模型．第一类为原始颜色线性回归模型 Baseline，直接输入未归一化的 RGB、HSV 及灰度均值与标准差，作为无物理约束的基准对照．第二类为物理引导岭回归模型 Physics-Ridge，输入经 95% 亮度分位 *P*_{95} 归一化的色相直方图、拮抗色梯度、空间频谱与截线全变分以及二维 {{kbar}} 特征，采用 *L*_{2} 正则化线性回归．第三类为梯度提升决策树 GBDT^{[10]}，输入相同的光照不变物理特征，代表非线性表格树集成方法；预实验表明随机森林与 LightGBM 的精度规律及封顶行为与 GBDT 一致，故下文以 GBDT 为代表．第四类为端到端二维卷积神经网络 2D-CNN，直接输入经 *P*_{95} 亮度归一化的试样裁剪图像，由 4 层卷积与空间池化构成．")
    add_body_p(doc, "全部交叉验证均按连续载荷段整段留出，以杜绝相邻帧相似造成的数据泄漏．面对新加工多孔试样孔缘自带的残余应力条纹，本文引入单帧空载清零处理，即仅拍摄 1 张空载图像并作特征差分来消除零点偏置：")
    add_single_col_equation(
        doc,
        m_txt("Δ") + m_bvar("x") + m_txt("(") + m_var("F") + m_txt(")") + m_op("=")
        + m_bvar("x") + m_txt("(") + m_var("F") + m_txt(")") + m_op("−") + m_bvar("x") + m_txt("(0)"),
        5,
    )
    add_body_p(doc, "当公开集预训练模型迁移至材料条纹值未知的新装置时，只需采集两个已知载荷点的图像建立直线映射，即可完成跨设备定标．")

    # 2 实验结果与分析
    add_h1(doc, "2　实验结果与分析")
    add_h2(doc, "2.1　公开数据集上的内插、外推与跨几何泛化")
    add_body_p(doc, "表 1 汇总了四类模型在 MultiPolar 公开集上的四项核心评测结果，包括单试样 Exp 1 的 7 折连续段留出内插与前 75% 载荷步训练后的高载外推，以及全 9 类试样的 4 折联合反演与 5 折未知多孔盘零样本泛化，简称 LOSO．图 2 则直观展示了超量程外推与跨几何零样本两项分布外任务的对比．")

    switch_columns(doc, num_cols=1)
    add_three_line_table(
        doc,
        "表 1　四类模型在 MultiPolar 公开集上的核心评测结果汇总",
        ["模型名称", "Exp 1 内插 MAE", "Exp 1 外推 MAE", "9 类联合 MAE", "未知多孔 LOSO MAE"],
        [
            ["Baseline", "8.78 步 (1.27% FS)", "25.30 步∗", "11.33% FS", "—"],
            ["Physics-Ridge (无 {{kbar}})", "10.27 步 (1.48% FS)", "68.77 步 (*r* = 0.66)", "4.72% FS", "9.44% FS (*R*^{2} = 0.80)"],
            ["Physics-Ridge (+{{kbar}})", "4.78 步 (0.69% FS)", "23.89 步 (*r* = 0.98)", "4.72% FS", "9.07% FS (*R*^{2} = 0.81)"],
            ["GBDT", "10.53 步 (1.52% FS)", "224.87 步 (封顶 ≤ 504)", "3.71% FS", "11.04% FS (*R*^{2} = 0.72)"],
            ["2D-CNN", "2.16 步 (0.31% FS)", "343.23 步 (分布外退化)", "1.08% FS", "16.02% FS (*R*^{2} = 0.47)"],
        ],
        col_widths_cm=[3.35, 3.15, 3.70, 2.25, 3.35],
        note_text="注：Exp 1 满量程为 693 步，外推训练上限为 526 步；LOSO 均采用单帧空载清零；标 ∗ 者仅在恒定光照下成立．",
        space_before=5.0, space_after=5.0,
    )
    switch_columns(doc, num_cols=2)

    add_body_p(doc, "表 1 与图 2 清晰地揭示了“分布内最优”与“分布外最优”之间的系统性转换．首先，在已知试样与训练量程内部，端到端 2D-CNN 凭借对局部彩色条纹空间结构的精细表征取得最高反演精度：在 Exp 1 上内插平均绝对误差低至 2.16 步，仅占满量程的 0.31%；在 9 类异构试样联合反演中全局误差也仅为 1.08%．相比之下，Baseline 因同时混入明场与暗场试样、光强变化方向相反，9 类联合误差上升至 11.33%．")

    switch_columns(doc, num_cols=1)
    add_figure_inline(
        doc,
        "fig2_ml_boundaries.png",
        "图 2　超越训练分布时的机器学习模型边界对比．(a) 单试样 Exp 1 在 526 步训练上限之后的超量程高载外推预测曲线；(b) 5 折未知多孔圆盘零样本泛化在无空载清零与单帧空载清零下的平均 MAE 对比",
        width_cm=15.6, space_before=3.0, space_after=6.0,
    )
    switch_columns(doc, num_cols=2)
    add_body_p(doc, "然而，一旦测试载荷超出 526 步的训练上限，各类模型的表现发生剧烈分化，如图 2(a) 所示．GBDT 受限于决策树叶节点无法输出大于训练极值的结果，预测值严格停滞在 503.5 步以下，外推误差高达 224.87 步．2D-CNN 面对训练中从未出现的高密度条纹发生严重的分布外退化，预测值反向回落，误差达 343.23 步．反观 Physics-Ridge，由于融合了在高载区持续线性递增的二维 {{kbar}} 特征，不仅将 Exp 1 内插误差由 10.27 步减半至 4.78 步，更将超量程外推误差大幅降低了 64.9% 至 23.89 步，外推趋势相关系数达到 +0.980．")
    add_body_p(doc, "在从未见过的全新多孔圆盘零样本测试中，同样的角色反转再次出现，如图 2(b) 所示．若不作空载清零，所有模型都会受到试样孔缘加工残余条纹的干扰而失效，决定系数均不高于 0.14．按式 (5) 引入单帧空载清零后，2D-CNN 因对训练试样的特定孔洞空间排布产生过拟合，零样本平均误差仍达 16.02%；GBDT 为 11.04%；而基于物理特征的 Physics-Ridge (+{{kbar}}) 取得了最低误差 9.07%，决定系数提升至 0.811．此外，在仅用明场圆盘 Exp 3 训练并直接预测暗场圆盘 Exp 2 的跨偏振场测试中，Baseline 相关系数跌至 −0.19，而物理回归模型无需暗场标定即取得 8.65% 的误差，线性相关性达 +0.947．")

    add_h2(doc, "2.2　实验室高阶洗白圆盘实测与光度扰动验证")
    add_body_p(doc, "图 3 给出了实验室采集的 9 帧高阶洗白对压圆盘实测验证结果．随着外加载荷在 132~708 N 范围内递增，圆盘中心区严重发白，未归一化像素梯度随载荷单调下降，与真实载荷呈显著负相关，相关系数为 −0.941，如图 3(a) 所示．与之相反，在左右自由边界侧翼清晰区提取的单标量 {{kflank}} 有效消去了洗白衰减振幅，与载荷的相关系数达到 +0.9971．此外，实验表明，直接在公开集 MultiPolar 全部 719 帧上训练得到的物理回归模型未经任何微调，对实验室实测单帧图像的零样本输出相关性也高达 +0.9982．")
    add_body_p(doc, "由于实测样本仅有 9 帧，无法从头训练 2D-CNN．在 9 折留一盲测中，单标量 {{kflank}} 与融合公开集迁移特征的 Transfer-Physics 模型的平均绝对误差分别为 15.10 N 与 16.44 N，仅占满量程 708 N 的 2.13% 与 2.32%，较 GBDT 的 47.20 N 降低了 65% 以上．进一步仅用载荷不超过 472 N 的前 7 帧训练以预测高载洗白的 583 N 与 708 N 两帧，结果如图 3(b) 所示：GBDT 预测值再次封顶在 471.8 N，外推误差高达 173.7 N；而 Transfer-Physics 将满载 708 N 预测为 712.8 N，外推平均误差仅 21.1 N，单标量 {{kflank}} 的外推误差亦为 40.8 N．")

    switch_columns(doc, num_cols=1)
    add_figure_inline(
        doc,
        "fig3_real_disk_validation.png",
        "图 3　实验室高阶洗白对压圆盘实测验证结果．(a) 未归一化梯度、{{kflank}} 与 MultiPolar 零样本输出随载荷的变化，插图为 *F* = 708 N 时的侧翼与中心洗白分区；(b) 高载洗白区外推，训练上限 *F* = 472 N；(c) 三轴模拟光度扰动下的留一 MAE",
        width_cm=15.6, space_before=4.0, space_after=5.0,
    )
    switch_columns(doc, num_cols=2)

    add_body_p(doc, "为检验各模型在非受控光照下的鲁棒性，在仅用正常光照训练的条件下，对测试图像数值模拟了背光亮度衰减至 70% 与 40%、叠加 +15 与 +35 灰阶环境杂散光以及 ±15% 暖冷色温漂移等光度扰动，结果如图 3(c) 所示．恒定光照下表现较好的 Baseline，其正常留一误差为 14.17 N，但在亮度降至 40% 时误差骤增至 960.5 N，增大 67.6 倍；在 +35 杂散光下误差升至 703.4 N，增大 49.5 倍．相比之下，单标量 {{kflank}} 在全部 7 种光照扰动下误差始终稳定在 14.82~16.64 N 之间，且对加性杂散光呈现零漂移特性；即便额外注入标准差为 15 灰阶的高斯噪声，其相关性仍保持在 0.993．为直观检验振幅归一化对光照波动的抑制效果，图 4 以 708 N 实测圆盘为例，对比了正常光照、亮度降至 40%、+35 灰阶杂散光与 +15% 暖色温偏移下的空间梯度分布．可见未归一化梯度在亮度降至 40% 时幅值衰减 60.0%，而除以交流振幅后四组归一化梯度图在统一色标下高度一致，侧翼特征值偏移均控制在 0.3% 以内．最后，直接调用公开集预训练物理模型，在实验室装置上任取跨度不低于 30% 量程的两个已知载荷点做直线定标，穷举全部 22 组达标组合后，其余 7 帧的平均盲测误差稳定在 15.89 N，即满量程的 2.24%．")

    switch_columns(doc, num_cols=1)
    add_figure_inline(
        doc,
        "fig4_photometric_invariance.png",
        "图 4　实验室 708 N 对压圆盘在不同模拟光照扰动下的振幅归一化空间梯度对比．(a) 四种光照下的输入图像与侧翼提取区；(b) 统一色标下的未归一化交流梯度分布；(c) 统一色标下的振幅归一化空间梯度分布",
        width_cm=14.2, space_before=1.5, space_after=4.0,
    )
    switch_columns(doc, num_cols=2)

    # 3 结论
    add_h1(doc, "3　结论")
    add_body_p(doc, "综合公开多试样数据集与实验室高阶洗白圆盘的实验结果，本文得出以下三点主要结论：")
    add_body_p(doc, "(1) 基于空间导数与信号振幅之比构造的振幅归一化条纹频率 {{kbar_eq}}，在物理机理上同时消去了光源亮度与高阶白光洗白衰减振幅．在实验室实测洗白圆盘上，侧翼单标量 {{kflank}} 将未归一化梯度与载荷的负相关 −0.941 改善为线性正相关 +0.9971，留一误差仅 2.13%，并在亮度降至 40% 与 +35 灰阶杂散光扰动下保持稳定．")
    add_body_p(doc, "(2) 不同机器学习模型在光弹载荷反演中具有清晰互补的适用范围．在试样与量程固定的训练分布内，2D-CNN 精度最高，单试样与 9 类联合误差分别低至 0.31% 与 1.08%．但跨越训练分布后，GBDT 受叶节点范围限制而封顶，2D-CNN 出现明显退化，而 Physics-Ridge (+{{kbar}}) 将单试样外推误差降低 64.9%，并结合单帧空载清零在未知多孔几何零样本测试中取得最低误差 9.07%．")
    add_body_p(doc, "(3) 公开数据集 MultiPolar 上预训练的物理引导模型具备良好的跨设备迁移能力，在实验室实测圆盘上的严格单图零样本相关系数达 0.9982，高载洗白外推误差仅 21.1 N；配合跨度不低于 30% 量程的两点线性标定，无需重新训练即可达到 2.24% 的盲测精度．")

    # 参考文献：小四黑体占两行；内容小五宋体，作者限前三位+et al，英文题目首字母大写其余小写
    add_h1(doc, "参考文献：")
    for r_txt in [
        "[1] Frocht M M. Photoelasticity: volume I[M]. New York: John Wiley and Sons, 1941.",
        "[2] Ramesh K. Digital photoelasticity[M]. Berlin: Springer, 2000.",
        "[3] Timoshenko S P, Goodier J N. Theory of elasticity[M]. 3rd ed. New York: McGraw-Hill, 1970.",
        "[4] Kirsch G. Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre[J]. Z. VDI, 1898, 42: 797-807.",
        "[5] Ajovalasit A, Petrucci G, Scafidi M. Review of RGB photoelasticity[J]. Opt. Lasers Eng., 2015, 68: 58-73.",
        "[6] Howell D, Behringer R P, Veje C. Stress fluctuations in a 2D granular Couette experiment[J]. Phys. Rev. Lett., 1999, 82(26): 5241-5244.",
        "[7] Daniels K E, Kollmer J E, Puckett J G. Photoelastic force measurements in granular materials[J]. Rev. Sci. Instrum., 2017, 88(5): 051808.",
        "[8] Briñez-de León J C, Rico-García M, Restrepo-Martínez A. PhotoelastNet: a deep convolutional neural network for interpreting photoelastic images[J]. Appl. Opt., 2022, 61(7): D50-D62.",
        "[9] Hernández-Gómez J C, Briñez-de León J C, Rico-García M, et al. MultiPolar: a multi-specimen white-light photoelastic dataset[J]. Data, 2026, 11(3): 55.",
        "[10] Friedman J H. Greedy function approximation: a gradient boosting machine[J]. Ann. Stat., 2001, 29(5): 1189-1232.",
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.left_indent = Pt(18); pf.first_line_indent = Pt(-18)
        pf.line_spacing = 1.18; pf.space_before = Pt(0); pf.space_after = Pt(0.8)
        pf.keep_together = True
        set_run_font(p.add_run(r_txt), cn="宋体", en="Times New Roman", size_pt=9.0)

    # 英文部分：单栏，严格按《大学物理》模板字号与格式
    switch_columns(doc, num_cols=1)
    add_thin_divider(doc, space_before=8.0, space_after=8.0)

    # 英文题目：小三加粗 (15 pt Times New Roman Bold)，居中
    p_et = doc.add_paragraph()
    p_et.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_et.paragraph_format.space_before = Pt(2); p_et.paragraph_format.space_after = Pt(6)
    p_et.paragraph_format.line_spacing = 1.25; p_et.paragraph_format.keep_with_next = True
    set_run_font(p_et.add_run("Physics-informed machine learning for\nwhite-light photoelastic load inversion"),
                 cn="Times New Roman", en="Times New Roman", size_pt=15.0, bold=True)

    # 英文作者：小四 (12 pt)，姓全大写，名首字母大写、双名连字符
    p_ea = doc.add_paragraph()
    p_ea.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ea.paragraph_format.space_before = Pt(0); p_ea.paragraph_format.space_after = Pt(4)
    p_ea.paragraph_format.keep_with_next = True
    add_rich_text(p_ea, "CHEN Ze-Wen^{1}, XIN Lin-Zhi^{1}, WU Yong-Qi^{1}, PI Ming-Tao^{1}, SONG Fei^{2}", cn="Times New Roman", en="Times New Roman", size_pt=12.0)

    # 英文单位：小五 (9 pt)
    p_eaff = doc.add_paragraph()
    p_eaff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eaff.paragraph_format.space_before = Pt(0); p_eaff.paragraph_format.space_after = Pt(8)
    p_eaff.paragraph_format.line_spacing = 1.25; p_eaff.paragraph_format.keep_with_next = True
    add_rich_text(p_eaff, "(1. Weixian College, Tsinghua University, Beijing 100084, China;\n2. Department of Physics, Tsinghua University, Beijing 100084, China)",
                  cn="Times New Roman", en="Times New Roman", size_pt=9.0)

    # Abstract：五号加粗标题 + 五号正体正文 (10.5 pt)，第三人称，不含公式/符号/文献
    p_eab = doc.add_paragraph()
    p_eab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_eab.paragraph_format.first_line_indent = Pt(21)
    p_eab.paragraph_format.line_spacing = 1.35
    p_eab.paragraph_format.space_before = Pt(0); p_eab.paragraph_format.space_after = Pt(6)
    set_run_font(p_eab.add_run("Abstract: "), cn="Times New Roman", en="Times New Roman", size_pt=10.5, bold=True)
    add_rich_text(
        p_eab,
        "To address gradient reversal and model degradation caused by illumination drift and high-order white-light washout in photoelastic load inversion, an amplitude-normalized fringe frequency feature is proposed to cancel both backlight intensity and contrast attenuation. Four representative models—raw-color linear regression, physics-informed ridge regression, gradient boosted decision trees, and a two-dimensional convolutional neural network—are evaluated on the public MultiPolar dataset and a laboratory washed-out disk. Within the training range, the convolutional neural network achieves the lowest mean absolute errors of 0.31% on a single specimen and 1.08% across nine specimens. Beyond the training distribution, physics-informed ridge regression outperforms tree and convolutional models, reducing high-load extrapolation error by 64.9% and reaching a zero-shot error of 9.07% on unseen porous geometries after single-frame zero-load taring. On the laboratory washed-out disk, the flank normalized fringe frequency achieves a linear correlation of 0.9971 with load, a leave-one-out error of 2.13%, and stability under simulated photometric perturbations, while cross-device transfer with two-point linear calibration reaches 2.24% accuracy.",
        cn="Times New Roman", en="Times New Roman", size_pt=10.5, base_italic=False,
    )

    # Key words：五号加粗标题 + 五号正体 (10.5 pt)，首字母小写
    p_ekw = doc.add_paragraph()
    p_ekw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_ekw.paragraph_format.first_line_indent = Pt(21)
    p_ekw.paragraph_format.line_spacing = 1.35
    p_ekw.paragraph_format.space_before = Pt(0); p_ekw.paragraph_format.space_after = Pt(0)
    set_run_font(p_ekw.add_run("Key words: "), cn="Times New Roman", en="Times New Roman", size_pt=10.5, bold=True)
    add_rich_text(p_ekw, "photoelasticity; machine learning; white-light washout; fringe frequency; load inversion",
                  cn="Times New Roman", en="Times New Roman", size_pt=10.5, base_italic=False)

    doc.save(OUT_DOCX)
    print("Built College Physics (《大学物理》) format paper:", OUT_DOCX)


if __name__ == "__main__":
    build_paper()
