import io
import traceback
from typing import Optional

# keep lightweight imports at top; heavy/optional libs imported inside functions
from pypdf import PdfReader
import docx

def _safe_bytesio(data: bytes) -> io.BytesIO:
    return io.BytesIO(data)

def load_txt(file) -> str:
    return file.read().decode("utf-8", errors="ignore")

def load_pdf_simple(file) -> str:
    reader = PdfReader(file)
    text = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        text.append(txt)
    return "\n".join(text)

def load_docx(file) -> str:
    doc = docx.Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

def load_document(uploaded_file, file_type: str) -> str:
    """
    Robust document loader supporting pdf, txt, docx.
    - Reads uploaded_file bytes once, reuses BytesIO for each extractor.
    - Tries multiple PDF extractors (PyMuPDF / pypdf / pdfplumber / tika).
    - Falls back to OCR (pytesseract) if available and no text found.
    - Prints tracebacks to the Streamlit server log for debugging.
    """
    data = uploaded_file.read()
    if not data:
        return ""

    file_type = (file_type or "").lower()
    last_exc: Optional[Exception] = None

    # Helper to return text if non-empty
    def _return_if_text(txt: Optional[str]) -> Optional[str]:
        if txt and txt.strip():
            # debug log
            print(f"load_document: extracted text length {len(txt)}")
            return txt.strip()
        return None

    # PDF processing
    if file_type == "pdf":
        # 1) PyMuPDF (fitz) - usually best for layout
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=data, filetype="pdf")
            pages = []
            for p in doc:
                try:
                    pages.append(p.get_text("text") or "")
                except Exception as e:
                    print("fitz page extract error:", e)
            text = "\n".join(pages).strip()
            res = _return_if_text(text)
            if res:
                return res
        except Exception as e:
            last_exc = e
            print("fitz extraction failed:", e)
            traceback.print_exc()

        # 2) pypdf (PdfReader)
        try:
            bio = _safe_bytesio(data)
            text = load_pdf_simple(bio)
            res = _return_if_text(text)
            if res:
                return res
        except Exception as e:
            last_exc = e
            print("pypdf extraction failed:", e)
            traceback.print_exc()

        # 3) pdfplumber (good for some PDFs)
        try:
            import pdfplumber
            with pdfplumber.open(_safe_bytesio(data)) as pdf:
                pages = []
                for p in pdf.pages:
                    try:
                        pages.append(p.extract_text() or "")
                    except Exception as e:
                        print("pdfplumber page extract error:", e)
                text = "\n".join(pages).strip()
                res = _return_if_text(text)
                if res:
                    return res
        except Exception as e:
            last_exc = e
            print("pdfplumber extraction failed:", e)
            traceback.print_exc()

        # 4) tika (requires Java) - general fallback
        try:
            from tika import parser
            parsed = parser.from_buffer(data)
            text = parsed.get("content") or ""
            res = _return_if_text(text)
            if res:
                return res
        except Exception as e:
            last_exc = e
            print("tika extraction failed:", e)
            traceback.print_exc()

        # 5) OCR fallback using pdfplumber to extract images + pytesseract (optional)
        try:
            import pdfplumber
            try:
                import pytesseract
                from PIL import Image
                ocr_texts = []
                with pdfplumber.open(_safe_bytesio(data)) as pdf:
                    for p in pdf.pages:
                        try:
                            # extract images on page and OCR them
                            images = p.images or []
                            for img_meta in images:
                                try:
                                    x0, top, x1, bottom = img_meta.get("x0"), img_meta.get("top"), img_meta.get("x1"), img_meta.get("bottom")
                                    # crop the page as image and OCR - may be heavy
                                    page_img = p.to_image(resolution=150)
                                    cropped = page_img.crop((x0, top, x1, bottom)).original
                                    txt = pytesseract.image_to_string(cropped)
                                    if txt and txt.strip():
                                        ocr_texts.append(txt)
                                except Exception as e:
                                    print("image OCR error:", e)
                        except Exception:
                            # try OCR on full page image
                            try:
                                page_img = p.to_image(resolution=150)
                                txt = pytesseract.image_to_string(page_img.original)
                                if txt and txt.strip():
                                    ocr_texts.append(txt)
                            except Exception as e2:
                                print("full page OCR error:", e2)
                ocr_combined = "\n".join(ocr_texts).strip()
                res = _return_if_text(ocr_combined)
                if res:
                    print("OCR fallback succeeded")
                    return res
            except Exception as e:
                print("OCR dependencies missing or OCR failed:", e)
        except Exception:
            # ignore if pdfplumber not available here
            pass

        # If all PDF extractors failed, log last exception and return empty
        if last_exc:
            print("All PDF extractors failed; last exception:", last_exc)
            traceback.print_exc()
        return ""

    # DOCX
    if file_type in ("docx", "doc"):
        try:
            bio = _safe_bytesio(data)
            text = load_docx(bio)
            res = _return_if_text(text)
            if res:
                return res
        except Exception as e:
            print("docx extraction failed:", e)
            traceback.print_exc()
            # fallback to plain decode
            try:
                return data.decode("utf-8", errors="ignore").strip()
            except Exception:
                return ""

    # TXT or unknown - try decode
    try:
        return data.decode("utf-8", errors="ignore").strip()
    except Exception:
        try:
            return data.decode("latin-1", errors="ignore").strip()
        except Exception:
            return ""
