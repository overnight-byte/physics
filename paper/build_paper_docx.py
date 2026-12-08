"""
Build the 4-page two-column Chinese physics inquiry paper (.docx) directly from paper/figures/:
  "基于物理引导机器学习的白光光弹性载荷反演与适用边界探究"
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


def m_var(text):
    return (
        f'<m:r><m:rPr><m:sty m:val="i"/></m:rPr>'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="18"/></w:rPr>'
        f'<m:t>{text}</m:t></m:r>'
    )


def m_bvar(text):
    return (
        f'<m:r><m:rPr><m:sty m:val="bi"/></m:rPr>'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:b/><w:sz w:val="18"/></w:rPr>'
        f'<m:t>{text}</m:t></m:r>'
    )


def m_txt(text):
    return (
        f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:eastAsia="宋体"/><w:sz w:val="18"/></w:rPr>'
        f'<m:t xml:space="preserve">{text}</m:t></m:r>'
    )


def m_op(text):
    return m_txt(f" {text} ")


def m_frac(num, den):
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def m_sub(base, sub):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def m_sup(base, sup):
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def m_delim(inner, beg="(", end=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def m_acc(base, chr_val="\u0304"):
    return f'<m:acc><m:accPr><m:chr m:val="{chr_val}"/></m:accPr><m:e>{base}</m:e></m:acc>'


def build_omath_el(inner_xml):
    return parse_xml(f'<m:oMath xmlns:m="{M_NS}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{inner_xml}</m:oMath>')


def apply_section_geometry(sec, num_cols=2):
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.75)
    sec.bottom_margin = Cm(1.75)
    sec.left_margin = Cm(1.6)
    sec.right_margin = Cm(1.6)
    sec.header_distance = Cm(0.85)
    sec.footer_distance = Cm(0.85)

    sectPr = sec._sectPr
    for old in sectPr.findall(qn("w:cols")):
        sectPr.remove(old)
    if num_cols == 2:
        sectPr.append(parse_xml(f'<w:cols {nsdecls("w")} w:num="2" w:space="397" w:equalWidth="1"/>'))
    else:
        sectPr.append(parse_xml(f'<w:cols {nsdecls("w")} w:num="1"/>'))


def switch_columns(doc, num_cols):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    apply_section_geometry(sec, num_cols=num_cols)
    sec.footer.is_linked_to_previous = True
    sec.header.is_linked_to_previous = True
    return sec


def set_run_font(run, cn="宋体", en="Times New Roman", size_pt=9.0, bold=False, italic=False, color=None):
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


def _emit_inline(p, text, cn, en, size_pt, bold=False, italic=False, color=None):
    token_re = re.compile(r"(\^\{[^}]+\}|_\{[^}]+\}|\*[^*]+\*)")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            set_run_font(p.add_run(text[pos:m.start()]), cn, en, size_pt, bold=bold, italic=italic, color=color)
        tok = m.group(0)
        if tok.startswith("^{"):
            r = p.add_run(tok[2:-1]); set_run_font(r, cn, en, size_pt, bold=bold, italic=italic, color=color); r.font.superscript = True
        elif tok.startswith("_{"):
            r = p.add_run(tok[2:-1]); set_run_font(r, cn, en, size_pt, bold=bold, italic=italic, color=color); r.font.subscript = True
        elif tok.startswith("*"):
            set_run_font(p.add_run(tok[1:-1]), cn, en, size_pt, bold=bold, italic=True, color=color)
        pos = m.end()
    if pos < len(text):
        set_run_font(p.add_run(text[pos:]), cn, en, size_pt, bold=bold, italic=italic, color=color)


def add_rich_text(p, text, cn="宋体", en="Times New Roman", size_pt=9.0, base_bold=False, base_italic=False, color=None):
    for seg in re.split(r"(\*\*.*?\*\*)", text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**") and len(seg) > 4:
            _emit_inline(p, seg[2:-2], cn, en, size_pt, bold=True, italic=base_italic, color=color)
        else:
            _emit_inline(p, seg, cn, en, size_pt, bold=base_bold, italic=base_italic, color=color)


def add_body_p(doc, text, indent=True, space_after=1.6, keep_with_next=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.first_line_indent = Pt(18) if indent else Pt(0)
    pf.line_spacing = 1.16
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    if keep_with_next:
        pf.keep_with_next = True
    add_rich_text(p, text, cn="宋体", en="Times New Roman", size_pt=9.0)
    return p


def add_h1(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(7.0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(text), cn="黑体", en="Times New Roman", size_pt=10.5, bold=True)
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4.5)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.keep_with_next = True
    add_rich_text(p, text, cn="黑体", en="Times New Roman", size_pt=9.2, base_bold=True)
    return p


def add_single_col_equation(doc, omath_inner_xml, eq_num):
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
        '<w:top w:w="18" w:type="dxa"/><w:bottom w:w="18" w:type="dxa"/>'
        '<w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/>'
        '</w:tblCellMar>'
    ))
    row = tbl.rows[0]
    row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for idx, w in enumerate([Cm(0.45), Cm(7.25), Cm(0.80)]):
        row.cells[idx].width = w
        row.cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_eq = row.cells[1].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(0.8); p_eq.paragraph_format.space_after = Pt(0.8)
    p_eq._p.append(build_omath_el(omath_inner_xml))

    p_num = row.cells[2].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(0.8); p_num.paragraph_format.space_after = Pt(0.8)
    set_run_font(p_num.add_run(f"({eq_num})"), cn="宋体", en="Times New Roman", size_pt=8.5)


def add_figure_inline(doc, img_filename, caption_text, width_cm=17.0, space_before=2.0, space_after=2.5):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(space_before)
    p_img.paragraph_format.space_after = Pt(1.2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(os.path.join(FIG_DIR, img_filename), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(space_after)
    p_cap.paragraph_format.line_spacing = 1.08
    add_rich_text(p_cap, caption_text, cn="宋体", en="Times New Roman", size_pt=8.0)


def add_three_line_table(doc, caption, headers, rows, col_widths_cm, font_pt=7.3, note_text=None, space_before=3.0, space_after=2.5):
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(space_before)
    p_cap.paragraph_format.space_after = Pt(1.5)
    p_cap.paragraph_format.line_spacing = 1.08
    p_cap.paragraph_format.keep_with_next = True
    add_rich_text(p_cap, caption, cn="黑体", en="Times New Roman", size_pt=8.0, base_bold=True)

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
        '<w:top w:w="24" w:type="dxa"/><w:bottom w:w="24" w:type="dxa"/>'
        '<w:left w:w="34" w:type="dxa"/><w:right w:w="34" w:type="dxa"/>'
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
        p.paragraph_format.space_before = Pt(0.5); p.paragraph_format.space_after = Pt(0.5)
        p.paragraph_format.line_spacing = 1.05; p.paragraph_format.keep_with_next = True
        add_rich_text(p, h_text, cn="黑体", en="Times New Roman", size_pt=font_pt, base_bold=True)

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
            p.paragraph_format.space_before = Pt(0.4); p.paragraph_format.space_after = Pt(0.4)
            p.paragraph_format.line_spacing = 1.05
            if not is_last:
                p.paragraph_format.keep_with_next = True
            add_rich_text(p, str(val), cn="宋体", en="Times New Roman", size_pt=font_pt)

    if note_text:
        p_n = doc.add_paragraph()
        p_n.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_n.paragraph_format.space_before = Pt(1.0); p_n.paragraph_format.space_after = Pt(space_after)
        p_n.paragraph_format.line_spacing = 1.06
        add_rich_text(p_n, note_text, cn="宋体", en="Times New Roman", size_pt=7.1)
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_before = Pt(0); p_sp.paragraph_format.space_after = Pt(max(0.5, space_after - 1.5))
        p_sp.paragraph_format.line_spacing = 0.4


def add_page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run_font(run, cn="宋体", en="Times New Roman", size_pt=8.5)
    run._r.extend([
        parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'),
        parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'),
        parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'),
        parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'),
    ])


def add_thin_divider(doc, space_before=3.0, space_after=3.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 0.25
    p._p.get_or_add_pPr().append(parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="A0AEC0"/></w:pBdr>'
    ))


def build_paper():
    doc = Document()
    sec0 = doc.sections[0]
    apply_section_geometry(sec0, num_cols=1)
    add_page_number_footer(sec0)

    p_t = doc.add_paragraph(); p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_before = Pt(1); p_t.paragraph_format.space_after = Pt(3)
    set_run_font(p_t.add_run("基于物理引导机器学习的白光光弹性载荷反演与适用边界探究"), cn="黑体", en="Times New Roman", size_pt=15.0, bold=True)

    p_a = doc.add_paragraph(); p_a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_a.paragraph_format.space_before = Pt(0); p_a.paragraph_format.space_after = Pt(1.5)
    add_rich_text(p_a, "[作者姓名]^{1)}   [指导教师]^{2)}", cn="仿宋", en="Times New Roman", size_pt=9.2)

    p_aff = doc.add_paragraph(); p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_before = Pt(0); p_aff.paragraph_format.space_after = Pt(4)
    add_rich_text(p_aff, "（1 清华大学物理实验 B01 探究实验课题组，北京 100084；2 清华大学物理系，北京 100084）",
                  cn="宋体", en="Times New Roman", size_pt=8.0)

    p_abs = doc.add_paragraph(); p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.left_indent = Cm(0.40); p_abs.paragraph_format.right_indent = Cm(0.40)
    p_abs.paragraph_format.line_spacing = 1.13; p_abs.paragraph_format.space_before = Pt(0.5); p_abs.paragraph_format.space_after = Pt(2.0)
    set_run_font(p_abs.add_run("摘  要  "), cn="黑体", en="Times New Roman", size_pt=8.4, bold=True)
    add_rich_text(
        p_abs,
        "直接用机器学习从低成本白光光弹照片反演外加载荷，面临两大物理难题：光照与杂散光波动会令纯颜色模型剧烈漂移；高载荷下白光条纹退色发白（“洗白”效应）会使传统像素梯度法非单调反转，且黑盒模型难以超量程外推与跨试样泛化。本文提出振幅归一化条纹频率 *k̄* = RMS(∇*c*_{AC})/RMS(*c*_{AC})，从数学上直接约去光源亮度与洗白衰减振幅，并在公开多试样数据集 MultiPolar（9 类 719 帧）与自建高阶洗白圆盘实拍集（增量读数 48–708）上，对比普通颜色基线（Baseline）、物理引导岭回归（Physics-Ridge）、梯度提升树（GBDT）与端到端卷积网络（2D-CNN）的适用边界。结果表明：在已知试样与训练量程内，2D-CNN 精度最优（单试样 0.31% FS，9 类联合 1.08% FS）；但一旦跨出训练分布，局面彻底反转——超量程外推中 GBDT 严格封顶、2D-CNN 显著退化，而 Physics-Ridge (+*k̄*) 将外推误差大降 64.9%；全新多孔几何零样本（结合单帧空载清零）中 Physics-Ridge (+*k̄*) 以 9.07% MAE 反超 GBDT 与 CNN；自建洗白圆盘上，单标量 *k̄*_{flank} 将实测梯度反转（*r* = −0.941）逆转为 +0.9971（留一误差 2.13% FS），40% 降亮与 +35 杂散光下零漂移（Baseline 崩塌 50–68 倍），配合公开集预训练物理模型与两点标定即可跨设备稳定达 2.24% FS 盲测精度。",
        cn="宋体", en="Times New Roman", size_pt=8.3
    )

    p_kw = doc.add_paragraph(); p_kw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_kw.paragraph_format.left_indent = Cm(0.40); p_kw.paragraph_format.right_indent = Cm(0.40)
    p_kw.paragraph_format.space_before = Pt(0); p_kw.paragraph_format.space_after = Pt(3)
    set_run_font(p_kw.add_run("关键词  "), cn="黑体", en="Times New Roman", size_pt=8.4, bold=True)
    add_rich_text(p_kw, "光弹法；机器学习；白光洗白；条纹频率；载荷反演", cn="宋体", en="Times New Roman", size_pt=8.3)
    add_thin_divider(doc, space_before=1.0, space_after=3.0)

    switch_columns(doc, num_cols=2)

    add_h1(doc, "1  引言")
    add_body_p(
        doc,
        "将透明双折射试样置于圆偏振白光场中受压，内部应力分布会呈现为彩色干涉条纹，外力越大条纹越密^{[1-4]}。传统定量测力需人工逐级数条纹或依赖单色相移装置^{[2]}；近年来，将单帧彩色照片直接送入机器学习模型（如卷积网络 PhotoelastNet^{[8]} 或颗粒力学像素梯度法 *G*^{2} = ⟨|∇*I*|^{2}⟩^{[6,7]}）实现免判级测力成为新方向。然而在低成本白光桌面实验中，纯数据驱动模型存在两大突出瓶颈：（1）**光照敏感**：依赖原始亮度或颜色的回归模型在灯光略微变暗或存在环境杂散光时误差即暴涨数十倍；（2）**高阶白光洗白与分布外失效**：当条纹超过 4 级后，红绿蓝多波长干涉错位抵消使画面发白模糊（“洗白”效应^{[5]}），导致普通像素梯度随外载反向下降；同时树模型受叶节点上限约束无法突破训练极值，深度学习遇未见高密度条纹或全新试样形状时亦大幅退化。"
    )
    add_body_p(
        doc,
        "为此，本文基于大学物理光弹原理构造可同时约去亮度与洗白衰减的物理特征——振幅归一化条纹频率 *k̄*，在公开多试样基准集与自建洗白圆盘实测集上系统对比四类代表性机器学习范式，明确其在量程内插、超量程外推、未知新几何与跨设备变光照下的适用边界。"
    )

    add_h1(doc, "2  物理机理与机器学习方法")
    add_h2(doc, "2.1  白光洗白梯度反转与“约分”条纹频率 *k̄*")
    add_body_p(doc, "厚度 *t*、材料条纹值 *f*_{σ} 的受力试样在圆偏振光路（图 1(a)）下消去等倾线后，主应力差与等差条纹级数 *N*（线弹性区内全场 *N* ∝ *F*）及暗/明场单色透射光强满足^{[1,2]}：")
    add_single_col_equation(doc, m_var("N") + m_op("=") + m_frac(m_var("t"), m_sub(m_var("f"), m_var("σ"))) + m_delim(m_sub(m_var("σ"), m_txt("1")) + m_op("−") + m_sub(m_var("σ"), m_txt("2"))), 1)
    add_single_col_equation(doc, m_sub(m_var("I"), m_txt("暗")) + m_op("=") + m_sub(m_var("I"), m_txt("0")) + m_sup(m_txt("sin"), m_txt("2")) + m_delim(m_var("πN")) + m_txt(",  ") + m_sub(m_var("I"), m_txt("明")) + m_op("=") + m_sub(m_var("I"), m_txt("0")) + m_sup(m_txt("cos"), m_txt("2")) + m_delim(m_var("πN")), 2)
    add_body_p(doc, "在白光照明下，低阶区（*N* < 3）三色条纹错开呈鲜艳彩虹；高阶区（*N* ≥ 4）不同波长明暗交错抵消，各通道对比度振幅 *A*(*N*) 剧烈衰减并趋近灰白均值 0.5（图 1(c)）^{[5]}。将去直流交流条纹记作局部余弦波 *c*_{AC}(*x*) ≈ *A*(*I*_{0}, *N*)cos(*kx*)（空间频率 *k* = 2*π*|∂*N*/∂*x*| 严格正比于外载 *F*），对空间求导得：")
    add_single_col_equation(doc, m_frac(m_txt("∂") + m_sub(m_var("c"), m_txt("AC")), m_txt("∂") + m_var("x")) + m_op("≈") + m_txt("−") + m_var("A") + m_delim(m_sub(m_var("I"), m_txt("0")) + m_txt(",") + m_var("N")) + m_var("k") + m_txt("sin") + m_delim(m_var("kx")), 3)
    add_body_p(doc, "可见普通梯度幅值 ∝ *A*(*I*_{0}, *N*) · *k*。进入高阶洗白区后，对比度 *A*(*N*) 的下降压过频率 *k* 的增长，导致梯度随外载反常下跌！图 1(d) 的对压圆盘白光仿真（中心级数 *N*_{0} = 8*P*/(*πDf*_{σ})^{[1,3]}）证实：传统 √⟨*G*^{2}⟩ 与未归一化颜色梯度分别在 *N*_{0} = 3.5 与 5.0 处见顶翻转，高阶区与载荷呈强负相关（*r* = −0.98 / −0.99）。")
    add_body_p(doc, "破解方法极其直观：将交流条纹空间梯度均方根（RMS）除以其自身振幅均方根，直接“约去”振幅 *A*(*I*_{0}, *N*)，定义**振幅归一化条纹频率** *k̄*：")
    add_single_col_equation(doc, m_acc(m_var("k"), "\u0304") + m_op("=") + m_frac(m_txt("RMS") + m_delim(m_txt("∇") + m_sub(m_var("c"), m_txt("AC"))), m_txt("RMS") + m_delim(m_sub(m_var("c"), m_txt("AC")))) + m_op("∝") + m_var("F"), 4)
    add_body_p(doc, "式 (4) 一举消除四类干扰：乘性光源亮度 *I*_{0} 分子分母精确约去；加性环境杂散光在红绿差分 *c* = *R* − *G* 与去直流中归零；明/暗场波形仅差负号，平方后完全一致；白光洗白衰减 *A*(*N*) 相互抵消，使 *k̄* 在 *N*_{0} = 0–14 全程单调线性增长（*r* = +0.984，圆盘自由边界侧翼清晰区 *k̄*_{flank} 更达 +0.994，图 1(d)）。")

    switch_columns(doc, num_cols=1)
    add_figure_inline(doc, "fig1_physics_washout_kbar.png", "图 1  白光圆偏振光路、代表性试样、白光 RGB 高阶洗白衰减及传统梯度反转 vs 归一化条纹频率 *k̄* 仿真验证", width_cm=17.0, space_before=1.5, space_after=2.0)
    switch_columns(doc, num_cols=2)

    add_h2(doc, "2.2  实验数据与四大机器学习对比框架")
    add_body_p(doc, "实验采用两套互补数据（图 1(b)）：（1）**公开多试样集 MultiPolar**^{[9]}，含 9 类连续加载试样（暗场方板圆孔 Exp 1、暗/明场圆盘孔 Exp 2/3、明场实心圆盘 Exp 4 及 5 类仿生多孔盘 Exp 5–9），原始 6,480 帧经相邻帧底噪阈值剔除首尾空行程/停机死帧并抽取显著演化锚点后，精炼为 **719 帧**高质量样本（载荷目标为有效加载进度 0–100% FS）；（2）**自建高阶洗白对压圆盘实拍集**，由普通彩色相机采集 9 帧阶梯加载暗场白光照片（传感器增量读数 *F* ∈ [48, 708]，因夹持预紧力初始中心已达约 4 级，满载逾 7 级严重发白），采用单图百分位阈值独立分割圆盘，在仍保持 1–3 级清晰彩纹的左右侧翼提取单标量 *k̄*_{flank}（高通去趋势窗宽 *W* = 115 px）。")
    add_body_p(doc, "为避免同质模型堆砌，本文对比最具代表性的 **“3 主力 + 1 反面对照”** 机器学习架构：（1）**Baseline（反面对照）**：直接输入未归一化 RGB/HSV/灰度均值与方差的线性回归；（2）**Physics-Ridge（主力物理线性）**：以 *P*_{95} 归一化色相直方图、拮抗色梯度、频谱/截线全变分及 2D *k̄* 等光照不变物理特征训练 *L*_{2} 岭回归；（3）**GBDT（主力表格树集成）**^{[10]}：输入相同物理特征的梯度提升决策树（实测随机森林与 LightGBM 规律高度一致）；（4）**2D-CNN（主力深度学习）**：输入 *P*_{95} 亮度归一化紧致裁剪图像（9 类联合扩展为 7 通道）的 4 层轻量卷积网络。")
    add_body_p(doc, "评测严格按连续载荷段整段留出以杜绝相邻帧泄漏。面向新加工多孔试样孔缘残余条纹干扰，引入**单帧空载清零**（仅拍 1 张空载图作特征差分消除零点偏置）：")
    add_single_col_equation(doc, m_txt("Δ") + m_bvar("x") + m_delim(m_var("F")) + m_op("=") + m_bvar("x") + m_delim(m_var("F")) + m_op("−") + m_bvar("x") + m_delim(m_txt("0")), 5)
    add_body_p(doc, "面向未知材料条纹值的新设备迁移，只需采集任意两个已知载荷点进行一次直线定标即可免重训换算真实载荷。")

    add_h1(doc, "3  实验结果与机器学习适用边界")
    add_h2(doc, "3.1  单试样（Exp 1）：题库内插 CNN 夺冠 vs 超量程外推“三岔口”")
    add_body_p(doc, "在中心圆孔方板 Exp 1（96 帧，满量程 693 步）上开展 7 折连续段留出内插（84 帧）及超量程高载外推（仅用前 75% 即 1–526 步训练，预测 533–693 步），结果见图 2 与表 1。")
    add_three_line_table(
        doc,
        "表 1  Exp 1 单试样内插与超量程外推（533–693 步）对比",
        ["模型配置", "内插 *R*^{2}", "内插 MAE", "外推 MAE", "外推 *r*"],
        [
            ["Baseline (原始颜色)", "0.9969", "8.78 (1.3%)", "25.30∗", "+0.928∗"],
            ["原 Physics-Ridge (无*k̄*)", "0.9949", "10.27 (1.5%)", "68.77", "+0.659"],
            ["**Physics-Ridge (+*k̄*)**", "**0.9988**", "**4.78 (0.69%)**", "**23.89**", "**+0.980**"],
            ["Boosting: GBDT", "0.9945", "10.53 (1.5%)", "224.87", "−0.907"],
            ["端到端 2D-CNN", "**0.9997**", "**2.16 (0.31%)**", "343.23", "−0.970"],
        ],
        col_widths_cm=[3.25, 1.10, 1.75, 1.25, 1.15],
        font_pt=7.2,
        note_text="注：误差为载荷步（括号为 %FS）；∗ 仅恒定光照下巧合有效，遇变光即崩。",
        space_before=2.0, space_after=2.0,
    )
    add_body_p(doc, "结果揭示清晰分化：（1）**物理特征互补增益**：普通灰度均值因周期折叠失效（*r* = 0.07）；孔周梯度在中低载线性度高（*r* = 0.971）但在高载趋缓，而 *k̄* 在高载区持续线性攀升（*r* = 0.882，图 2(a)），融入 *k̄* 使 Physics-Ridge 内插误差减半至 **4.78 步（0.69% FS）**、外推误差骤降 **64.9%** 至 **23.89 步**（*r* = 0.980）；（2）**题库内插 2D-CNN 碾压第一**：误差仅 **2.16 步（0.31% FS）**；（3）**超量程外推呈现经典“三岔口”**（图 2(c)）：跨过 526 步训练上限后，GBDT 因决策树叶节点输出不能超过训练最大值而**严格封顶在 503.5 步以下**；2D-CNN 面对未见过的高密度条纹发生分布外（OOD）向下退化（MAE = 343.2）；唯有具备线性物理归纳偏置的 Physics-Ridge (+*k̄*) 稳健穿透训练边界。")

    switch_columns(doc, num_cols=1)
    add_figure_inline(doc, "fig2_exp1_interp_extrap.png", "图 2  Exp 1 物理特征互补、量程内插精度对比（CNN 最优）及超量程外推“三岔口”分化（物理模型胜出）", width_cm=17.0, space_before=1.0, space_after=2.0)
    switch_columns(doc, num_cols=2)

    add_h2(doc, "3.2  9 类多试样：已知几何联合反演 vs 未知多孔零样本反转")
    add_body_p(doc, "将测试扩展至 MultiPolar 全部 9 类异构试样（719 帧），对比同分布 9 类联合 4 折反演（574 测试帧）与 5 折未知多孔盘零样本泛化（LOSO，轮流整盘留出 Exp 5–9 中 1 种全新孔洞排布试样），结果见图 3 与表 2。")
    add_three_line_table(
        doc,
        "表 2  MultiPolar 9 类联合反演与未知多孔盘 LOSO 零样本对比",
        ["模型名称", "联合 *R*^{2}", "联合 MAE", "LOSO 无清零", "LOSO 清零"],
        [
            ["Baseline (原始)", "0.5662", "11.33%", "—", "—"],
            ["**Physics-Ridge (+*k̄*)**", "0.9197", "4.72%", "20.91%", "**9.07% / 0.811**"],
            ["Boosting: GBDT", "0.9312", "3.71%", "18.06%", "11.04% / 0.724"],
            ["Universal 2D-CNN", "**0.9910**", "**1.08%**", "21.96%", "16.02% / 0.467"],
        ],
        col_widths_cm=[2.65, 1.10, 1.25, 1.45, 2.05],
        font_pt=7.2,
        note_text="注：误差为 %FS；LOSO 清零列为 MAE / *R*^{2}（无 *k̄* 物理回归为 9.44%）。",
        space_before=2.0, space_after=2.0,
    )
    add_body_p(doc, "两项测试呈现彻底的**“内插冠军 vs 泛化冠军角色反转”**：（1）在见过的 9 类试样联合反演中，7 通道 Universal 2D-CNN 以 **1.08% FS**（多孔盘均值仅 0.52%）横扫全场，而 Baseline 因同时混入明场与暗场亮暗反相，误差崩塌至 11.33%；（2）跨入从未见过的全新多孔形状（LOSO），不做空载清零时所有模型均因加工残余条纹集体失效（*R*^{2} ≤ 0.14）；按式 (5) 引入单帧 *F* = 0 空载清零后，2D-CNN 因死记硬背训练试样的孔洞空间位置泛化最差（16.02%），GBDT 居中（11.04%），而 **Physics-Ridge (+*k̄*) 以 9.07% MAE（*R*^{2} = 0.811）反超夺冠**！此外，在明场 Exp 3 直接零样本预测暗场 Exp 2 的跨偏振场测试中，Baseline 完全失效（反向 *r* = −0.19），而物理模型无需暗场标定即达 8.65% 误差（*r* = +0.947）。")

    switch_columns(doc, num_cols=1)
    add_figure_inline(doc, "fig3_all9_and_loso.png", "图 3  MultiPolar 全 9 类试样联合反演（CNN 最优）与 5 折未知多孔盘零样本泛化（物理模型反超 CNN）", width_cm=16.8, space_before=1.0, space_after=2.0)
    switch_columns(doc, num_cols=2)

    add_h2(doc, "3.3  自建高阶洗白圆盘：实测反转破解、抗光照漂移与跨设备迁移")
    add_body_p(doc, "在自建 9 帧高阶洗白对压圆盘实拍照片上，上述物理机理与模型边界获直接实测验证（图 4）：（1）**实测梯度反转与 *k̄* 破局**（图 4(a)）：载荷由 132 增至 708 时，圆盘中心严重发白导致普通像素梯度单调下跌（***r* = −0.941**）；而侧翼清晰区单标量 *k̄*_{flank} 约去洗白振幅，将相关性一举逆转为 **+0.9971**，完全未见过自建硬件的 MultiPolar 719 帧预训练物理模型零样本输出相关性更达 **+0.9982**！（2）**小样本留一与高载洗白外推**（图 4(b)–(c)）：9 帧样本无法训练 2D-CNN；单标量 *k̄*_{flank} 与跨设备融合模型 Transfer-Physics 的 9 折留一 MAE 仅 **15.10（2.13% FS）**与 **16.44（2.32% FS）**，较 GBDT（47.20）降低 65% 以上；仅用 *F* ≤ 472 训练预测高载洗白的 583 与 708 时，GBDT 再次水平封顶于 471.8（外推 MAE = 173.7），而 **Transfer-Physics 将 708 精准预测为 712.8（外推 MAE 仅 21.1，降 8.2 倍）**。")
    add_body_p(doc, "（3）**三轴光度扰动拆穿基线假象**（图 4(d)）：仅在正常光照下训练，测试图施加屏幕降亮（70%/40%）、环境杂散光（+15/+35 灰阶）与白平衡色温偏移（±15%）。恒定光照下看似准确的 Baseline（14.17）在 40% 降亮下暴涨 **67.6 倍至 960.5**、+35 杂散光下暴涨 **49.5 倍至 703.4**；反观单标量 *k̄*_{flank} 全程稳如磐石（**14.82–16.64，加性杂散光漂移精确为 0.00**），且额外注入重度相机噪声 *σ*_{n} = 15 后相关性仍保持 0.993。（4）**跨设备极简两点标定**：直接调用 MultiPolar 719 帧预训练物理模型，在新设备上无需重训，任取跨度 ≥ 30% 量程的两个已知载荷点做线性定标（穷举 22 组达标组合），在其余 7 帧上平均盲测误差稳定低至 **2.24% FS**。综合全文三大考场，表 3 给出四大机器学习范式的适用边界与工程选型指南。")

    switch_columns(doc, num_cols=1)
    add_figure_inline(doc, "fig4_real_disk_validation.png", "图 4  自建高阶洗白圆盘实测验证：（a）梯度反转与 *k̄*/零样本解调；（b）9 折留一；（c）高载洗白外推；（d）三轴光度扰动", width_cm=16.2, space_before=1.0, space_after=1.8)
    add_three_line_table(
        doc,
        "表 3  白光光弹性载荷反演四大机器学习范式适用边界与工程选型指南",
        ["模型范式", "量程内插精度", "光照/洗白鲁棒", "超量程外推", "跨几何/跨设备泛化", "推荐适用场景"],
        [
            ["Baseline (原始颜色)", "高（仅冻结光照）", "极差（崩塌 50–68×）", "伪外推（变光崩）", "极差（明暗场冲突）", "仅作反面对照，工程禁用"],
            ["**Physics-Ridge (+*k̄*)**", "高（0.69% FS）", "**极强（*k̄* 零漂移）**", "**唯一稳健外推**", "**最优（LOSO 9.07% / 迁移 *r*=0.998）**", "变光照、高阶洗白、跨试样/跨设备两点标定"],
            ["Boosting: GBDT", "中高（1.5–3.7%）", "强（物理归一化）", "失效（严格封顶）", "中等（LOSO 11.04%）", "中小样本表格非线性拟合（限已知量程内）"],
            ["**端到端 2D-CNN**", "**最优（0.31%/1.08%）**", "强（*P*_{95} 归一化）", "失效（OOD 退化）", "弱（LOSO 16.02%）", "样本充足、试样与量程固定的高精度监测"],
        ],
        col_widths_cm=[2.75, 2.35, 2.75, 2.45, 3.35, 3.75],
        font_pt=7.2, space_before=1.0, space_after=2.0,
    )
    switch_columns(doc, num_cols=2)

    add_h1(doc, "4  结论")
    add_body_p(doc, "（1）**振幅归一化条纹频率 *k̄* 破解光照漂移与白光洗白反转**：通过梯度 RMS 与振幅 RMS 相除直接约去光源亮度与洗白对比度衰减，在自建洗白圆盘上将普通梯度反转（*r* = −0.941）逆转为 +0.9971（单标量留一误差 2.13% FS），40% 降亮与 +35 杂散光下零漂移（Baseline 崩塌 50–68 倍）。")
    add_body_p(doc, "（2）**机器学习模型存在清晰的“内插 vs 泛化”适用边界**：在零件与量程固定的训练分布内，2D-CNN 精度最优（0.31% / 1.08% FS）；但跨出训练分布后角色彻底反转——超量程外推中 GBDT 严格封顶、2D-CNN 退化，而 Physics-Ridge (+*k̄*) 误差骤降 64.9%；全新多孔零样本中结合单帧空载清零的 Physics-Ridge (+*k̄*) 以 9.07% MAE 反超 GBDT 与 CNN。")
    add_body_p(doc, "（3）**公开集预训练物理模型可极简迁移至低成本桌面设备**：MultiPolar 预训练模型在自建圆盘上零样本相关达 0.9982，高载洗白外推 MAE 仅 21.1，配合跨度 ≥ 30% 量程的两点直线定标即可免重训稳定达 2.24% FS 测力精度。")

    add_h1(doc, "参考文献")
    for r_txt in [
        "[1] Frocht M M. Photoelasticity: Volume I[M]. New York: John Wiley and Sons, 1941.",
        "[2] Ramesh K. Digital Photoelasticity[M]. Berlin: Springer, 2000.",
        "[3] Timoshenko S P, Goodier J N. Theory of Elasticity[M]. 3rd ed. New York: McGraw-Hill, 1970.",
        "[4] Kirsch G. Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre[J]. Z. VDI, 1898, 42: 797–807.",
        "[5] Ajovalasit A, Petrucci G, Scafidi M. Review of RGB photoelasticity[J]. Opt. Lasers Eng., 2015, 68: 58–73.",
        "[6] Howell D, Behringer R P, Veje C. Stress fluctuations in a 2D granular Couette experiment[J]. Phys. Rev. Lett., 1999, 82(26): 5241–5244.",
        "[7] Daniels K E, Kollmer J E, Puckett J G. Photoelastic force measurements in granular materials[J]. Rev. Sci. Instrum., 2017, 88(5): 051808.",
        "[8] Briñez-de León J C, Rico-García M, Restrepo-Martínez A. PhotoelastNet[J]. Appl. Opt., 2022, 61(7): D50–D62.",
        "[9] Hernández-Gómez J C, Briñez-de León J C, Rico-García M, et al. MultiPolar[J]. Data, 2026, 11(3): 55.",
        "[10] Friedman J H. Greedy function approximation: A gradient boosting machine[J]. Ann. Stat., 2001, 29(5): 1189–1232.",
    ]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format; pf.left_indent = Pt(14); pf.first_line_indent = Pt(-14)
        pf.line_spacing = 1.07; pf.space_before = Pt(0); pf.space_after = Pt(0.8)
        set_run_font(p.add_run(r_txt), cn="宋体", en="Times New Roman", size_pt=7.4)

    switch_columns(doc, num_cols=1)
    add_thin_divider(doc, space_before=2.5, space_after=2.5)

    p_et = doc.add_paragraph(); p_et.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_et.paragraph_format.space_before = Pt(1); p_et.paragraph_format.space_after = Pt(1.5); p_et.paragraph_format.keep_with_next = True
    set_run_font(p_et.add_run("Physics-Informed Machine Learning for White-Light Photoelastic Load Inversion and Its Operating Boundaries"), cn="Times New Roman", en="Times New Roman", size_pt=9.6, bold=True)

    p_ea = doc.add_paragraph(); p_ea.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ea.paragraph_format.space_before = Pt(0); p_ea.paragraph_format.space_after = Pt(1.0); p_ea.paragraph_format.keep_with_next = True
    add_rich_text(p_ea, "[Author Name]^{1)}   [Advisor Name]^{2)}", cn="Times New Roman", en="Times New Roman", size_pt=8.2)

    p_eaff = doc.add_paragraph(); p_eaff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eaff.paragraph_format.space_before = Pt(0); p_eaff.paragraph_format.space_after = Pt(2.5); p_eaff.paragraph_format.keep_with_next = True
    add_rich_text(p_eaff, "(1. Physics Experiment B01 Research Group, Tsinghua University, Beijing 100084, China; 2. Department of Physics, Tsinghua University, Beijing 100084, China)",
                  cn="Times New Roman", en="Times New Roman", size_pt=7.5)

    p_eab = doc.add_paragraph(); p_eab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_eab.paragraph_format.left_indent = Cm(0.25); p_eab.paragraph_format.right_indent = Cm(0.25)
    p_eab.paragraph_format.line_spacing = 1.08; p_eab.paragraph_format.space_before = Pt(0); p_eab.paragraph_format.space_after = Pt(2.0)
    set_run_font(p_eab.add_run("Abstract: "), cn="Times New Roman", en="Times New Roman", size_pt=7.8, bold=True, italic=True)
    add_rich_text(
        p_eab,
        "Machine learning load inversion from low-cost white-light photoelastic images suffers from illumination/stray-light drift and high-order white-light washout, which causes naive intensity gradients (*G*^{2}) to invert and black-box models to fail out-of-distribution. We introduce an amplitude-normalized fringe frequency *k̄* = RMS(∇*c*_{AC})/RMS(*c*_{AC}) that directly cancels backlight intensity and washout contrast decay, and benchmark four paradigms—raw-color Baseline, Physics-Ridge, GBDT, and 2D-CNN—across the public MultiPolar dataset (9 specimens, 719 frames) and an in-house washed-out Brazilian disk (load 48–708). While 2D-CNN leads in-range interpolation (0.31% FS single-specimen; 1.08% FS all-nine), performance reverses outside the training distribution: beyond the training ceiling, GBDT caps and 2D-CNN degrades whereas Physics-Ridge (+*k̄*) cuts extrapolation error by 64.9%; on unseen porous geometries with single-frame zero-load taring, Physics-Ridge (+*k̄*) outperforms GBDT and 2D-CNN (9.07% MAE); and on the washed-out disk, scalar flank *k̄*_{flank} reverses naive gradient breakdown (*r* = −0.941 to +0.9971; 2.13% FS LOOCV MAE) with virtually zero drift under 40% dimming and +35 stray light (Baseline collapses 50–68×), pairing with MultiPolar zero-shot transfer (*r* = 0.9982) and two-point calibration to achieve 2.24% FS cross-device accuracy.",
        cn="Times New Roman", en="Times New Roman", size_pt=7.7, base_italic=True,
    )

    p_ekw = doc.add_paragraph(); p_ekw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_ekw.paragraph_format.left_indent = Cm(0.25); p_ekw.paragraph_format.right_indent = Cm(0.25)
    p_ekw.paragraph_format.space_before = Pt(0); p_ekw.paragraph_format.space_after = Pt(0)
    set_run_font(p_ekw.add_run("Keywords: "), cn="Times New Roman", en="Times New Roman", size_pt=7.8, bold=True)
    add_rich_text(p_ekw, "photoelasticity; machine learning; white-light washout; fringe frequency; load inversion",
                  cn="Times New Roman", en="Times New Roman", size_pt=7.7, base_italic=True)

    doc.save(OUT_DOCX)
    print("Built 4-page two-column paper:", OUT_DOCX)


if __name__ == "__main__":
    build_paper()
