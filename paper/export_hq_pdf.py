"""
Export the Word paper (.docx) to a publication-grade PDF where all 4 figures are
replaced with their TRUE 100% VECTOR Matplotlib PDFs (infinite zoom sharpness,
zero MS Word 200-DPI JPEG downsampling!).
"""
import os
import win32com.client
import pymupdf

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(PAPER_DIR))
FIG_DIR = os.path.join(PAPER_DIR, "figures")

DOCX_PATH = os.path.join(ROOT_DIR, "基于物理引导机器学习的白光光弹性载荷反演与适用边界探究.docx")
PDF_PATH = os.path.join(ROOT_DIR, "基于物理引导机器学习的白光光弹性载荷反演与适用边界探究.pdf")
TMP_PDF = os.path.join(PAPER_DIR, "_tmp_word_export.pdf")

VECTOR_FIGS = [
    os.path.join(FIG_DIR, "fig1_physics_washout_kbar.pdf"),
    os.path.join(FIG_DIR, "fig2_ml_boundaries.pdf"),
    os.path.join(FIG_DIR, "fig3_real_disk_validation.pdf"),
    os.path.join(FIG_DIR, "fig4_photometric_invariance.pdf"),
]


def export_hq_pdf():
    # 1. Export via MS Word COM using Print-quality ExportAsFixedFormat
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    try:
        doc = word.Documents.Open(os.path.abspath(DOCX_PATH))
        # wdExportFormatPDF=17, wdExportOptimizeForPrint=0
        doc.ExportAsFixedFormat(
            OutputFileName=os.path.abspath(TMP_PDF),
            ExportFormat=17,
            OpenAfterExport=False,
            OptimizeFor=0,
            BitmapMissingFonts=False,
            UseISO19005_1=False,
        )
        doc.Close(False)
    finally:
        word.Quit()

    # 2. Replace the 4 Word-downsampled raster images with TRUE 100% VECTOR Matplotlib PDFs!
    pdf = pymupdf.open(TMP_PDF)
    found_imgs = []
    for pno, page in enumerate(pdf):
        for img in page.get_images(full=True):
            xref = img[0]
            rects = page.get_image_rects(xref)
            if rects:
                found_imgs.append((pno, xref, rects[0]))

    if len(found_imgs) != len(VECTOR_FIGS):
        raise RuntimeError(f"Expected {len(VECTOR_FIGS)} embedded figures in PDF, found {len(found_imgs)}")

    for idx, ((pno, xref, rect), vec_path) in enumerate(zip(found_imgs, VECTOR_FIGS), 1):
        page = pdf[pno]
        # Delete Word's downsampled blurry raster image and stamp true vector PDF into exact rect
        page.delete_image(xref)
        vec_doc = pymupdf.open(vec_path)
        page.show_pdf_page(rect, vec_doc, 0, keep_proportion=True)
        vec_doc.close()
        print(f"Embedded true vector Fig {idx} onto Page {pno + 1} at rect={tuple(round(v, 1) for v in rect)}")

    pdf.save(PDF_PATH, garbage=4, deflate=True)
    n_pages = len(pdf)
    pdf.close()
    if os.path.exists(TMP_PDF):
        os.remove(TMP_PDF)
    print(f"Exported HQ Vector-Figure PDF ({n_pages} pages): {PDF_PATH}")


if __name__ == "__main__":
    export_hq_pdf()
