from contextlib import closing
from functools import lru_cache
from threading import Lock

import onnxruntime
import pypdfium2 as pdfium
from rapidocr import RapidOCR


class PdfOcrError(ValueError):
    """The OCR engine could not finish processing a PDF."""


_ocr_lock = Lock()


@lru_cache(maxsize=1)
def _ocr_engine() -> RapidOCR:
    onnxruntime.disable_telemetry_events()
    return RapidOCR(params={"Global.log_level": "warning"})


def recognize_pdf_pages(content: bytes, page_numbers: list[int]) -> dict[int, str]:
    if not page_numbers:
        return {}
    recognized = {}
    # PDFium must not be called from multiple threads simultaneously.
    with _ocr_lock:
        page_number = page_numbers[0]
        try:
            with closing(pdfium.PdfDocument(content)) as pdf:
                engine = _ocr_engine()
                for page_number in page_numbers:
                    with closing(pdf[page_number]) as page:
                        scale = min(300 / 72, 3500 / max(page.get_size()))
                        with closing(page.render(scale=scale)) as bitmap:
                            result = engine(bitmap.to_numpy())
                    recognized[page_number] = "\n".join(result.txts or ())
        except Exception as exc:
            raise PdfOcrError(f"OCR could not process PDF page {page_number + 1}.") from exc
    return recognized
