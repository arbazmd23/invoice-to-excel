"""
Invoice Extractor — Core Engine
Handles: PDF/image loading, multi-page grouping, Gemini extraction, Excel export.
"""

import io
import json
import logging
import re
import time
from typing import Callable, Optional

from google import genai
from google.genai import types as genai_types
import fitz  # PyMuPDF
from PIL import Image
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from tenacity import retry, stop_after_attempt, wait_exponential

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

EXTRACTION_PROMPT = """You are a precise invoice data extraction system.

FIRST — decide if this document is an invoice.
An invoice is a commercial document issued by a seller to a buyer requesting payment for goods or services.
If the document is NOT an invoice (e.g. bank statement, payslip, account summary, report, contract, receipt without seller/buyer) →
return ONLY: {"not_invoice": true}

If it IS an invoice, extract the data and return the JSON below.

STRICT RULES:
1. Extract ONLY values that are CLEARLY VISIBLE in the image. Do NOT guess or infer.
2. Missing or unclear fields → return null. Never return 0 or "" for missing data.
3. Numbers → numeric value only, no currency symbols or commas (e.g. 1234.56).
4. Dates → YYYY-MM-DD format if possible, otherwise keep original.
5. Multiple images = ONE multi-page invoice. Combine info from all pages.
6. Line items → extract EVERY item, do not skip any.

Return EXACTLY this JSON — no extra keys:

{
  "invoice_number": null,
  "invoice_date": null,
  "due_date": null,
  "currency": null,

  "from_name": null,
  "from_address": null,
  "from_gstin": null,

  "to_name": null,
  "to_address": null,
  "to_gstin": null,

  "line_items": [
    {
      "description": null,
      "quantity": null,
      "unit_price": null,
      "amount": null
    }
  ],

  "subtotal": null,
  "discount": null,
  "cgst_rate": null,
  "cgst_amount": null,
  "sgst_rate": null,
  "sgst_amount": null,
  "igst_rate": null,
  "igst_amount": null,
  "other_tax_name": null,
  "other_tax_amount": null,
  "grand_total": null,
  "amount_paid": null,
  "balance_due": null,
  "notes": null
}"""

CONTINUATION_PROMPT = """Look at these two invoice images.
Is the SECOND image a continuation (next page) of the SAME invoice as the FIRST?

Reply with ONLY: YES or NO

YES = same invoice, page 2 or later
NO  = different invoice"""

# ---------------------------------------------------------------------------
# Field definitions
# ---------------------------------------------------------------------------

NUMERIC_FIELDS = {
    "subtotal", "discount",
    "cgst_amount", "sgst_amount", "igst_amount", "other_tax_amount",
    "grand_total", "amount_paid", "balance_due",
}

LINE_ITEM_NUMERIC = {"quantity", "unit_price", "amount"}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp", ".heic"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_float(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^\d.\-]", "", value.replace(",", ""))
        try:
            return float(cleaned) if cleaned not in ("", "-") else None
        except ValueError:
            return None
    return None


def _normalize(data: dict) -> dict:
    """Ensure all fields exist, numeric fields are float, line_items is a list."""
    defaults = {
        "invoice_number": None, "invoice_date": None, "due_date": None, "currency": None,
        "from_name": None, "from_address": None, "from_gstin": None,
        "to_name": None, "to_address": None, "to_gstin": None,
        "line_items": [],
        "subtotal": None, "discount": None,
        "cgst_rate": None, "cgst_amount": None,
        "sgst_rate": None, "sgst_amount": None,
        "igst_rate": None, "igst_amount": None,
        "other_tax_name": None, "other_tax_amount": None,
        "grand_total": None, "amount_paid": None, "balance_due": None,
        "notes": None,
    }
    result = {**defaults, **data}

    for f in NUMERIC_FIELDS:
        result[f] = _to_float(result.get(f))

    items = result.get("line_items")
    if not isinstance(items, list):
        items = []
    for item in items:
        for f in LINE_ITEM_NUMERIC:
            item[f] = _to_float(item.get(f))
    result["line_items"] = items

    return result


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _resize(img: Image.Image, max_px: int = 2048) -> Image.Image:
    w, h = img.size
    if max(w, h) > max_px:
        r = max_px / max(w, h)
        img = img.resize((int(w * r), int(h * r)), Image.LANCZOS)
    return img


# ---------------------------------------------------------------------------
# Invoice Extractor
# ---------------------------------------------------------------------------

class InvoiceExtractor:
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash"):
        self._client = genai.Client(api_key=api_key)
        self._model = model_name

    # --- File loading -------------------------------------------------------

    @staticmethod
    def pdf_to_images(file_bytes: bytes, dpi: int = 200) -> list:
        images = []
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        for page in doc:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(_resize(img))
        doc.close()
        return images

    @staticmethod
    def load_image(file_bytes: bytes) -> Image.Image:
        img = Image.open(io.BytesIO(file_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")
        return _resize(img)

    # --- Gemini calls -------------------------------------------------------

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=3, max=60))
    def _extract(self, images: list) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=[EXTRACTION_PROMPT] + images,
            config=genai_types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        return response.text

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=3, max=30))
    def _check(self, img1: Image.Image, img2: Image.Image) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=[CONTINUATION_PROMPT, img1, img2],
            config=genai_types.GenerateContentConfig(temperature=0, max_output_tokens=5),
        )
        return response.text

    # --- Core logic ---------------------------------------------------------

    def is_continuation(self, img1: Image.Image, img2: Image.Image) -> bool:
        try:
            return self._check(img1, img2).strip().upper().startswith("YES")
        except Exception as exc:
            logger.warning("Continuation check failed: %s", exc)
            return False

    def extract(self, images: list) -> dict:
        raw = self._extract(images)
        clean = _strip_fences(raw)
        try:
            data = json.loads(clean)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Gemini returned invalid JSON: {exc}\n\nRaw:\n{raw[:400]}") from exc
        if data.get("not_invoice"):
            raise ValueError("Not an invoice — this document appears to be a statement, report, or other non-invoice file.")
        return _normalize(data)

    def _group(self, named: list, cb: Optional[Callable]) -> list:
        """Group consecutive (name, img) pairs that belong to the same invoice."""
        if not named:
            return []
        groups, cur_names, cur_imgs = [], [named[0][0]], [named[0][1]]
        for name, img in named[1:]:
            if cb:
                cb(f"   Checking: is '{name}' continuation of previous?")
            if self.is_continuation(cur_imgs[-1], img):
                cur_names.append(name)
                cur_imgs.append(img)
                if cb:
                    cb(f"   → Yes, grouped with {cur_names[0]}")
            else:
                groups.append((" + ".join(cur_names), cur_imgs))
                cur_names, cur_imgs = [name], [img]
                if cb:
                    cb(f"   → New invoice starts at {name}")
        groups.append((" + ".join(cur_names), cur_imgs))
        return groups

    # --- Public API ---------------------------------------------------------

    def process_files(
        self,
        files: list,
        auto_group: bool = True,
        request_delay: float = 1.0,
        progress_cb: Optional[Callable] = None,
    ) -> list:
        """
        Process (filename, bytes) tuples. Returns list of invoice dicts.
        Each dict has: _source, _status ('success'|'error'), _pages, _error.
        """
        pdfs = [(n, b) for n, b in files if n.lower().endswith(".pdf")]
        imgs = [(n, b) for n, b in files if any(n.lower().endswith(e) for e in IMAGE_EXTENSIONS)]
        results = []

        # PDFs
        for name, data in pdfs:
            if progress_cb:
                progress_cb(f"📄 Converting PDF: {name}")
            try:
                pages = self.pdf_to_images(data)
                if progress_cb:
                    progress_cb(f"🔍 Extracting ({len(pages)} page(s)): {name}")
                inv = self.extract(pages)
                inv.update({"_source": name, "_status": "success", "_pages": len(pages)})
                results.append(inv)
                if progress_cb:
                    progress_cb(f"✅ Done: {name}")
                time.sleep(request_delay)
            except Exception as exc:
                logger.error("%s failed: %s", name, exc)
                results.append({"_source": name, "_status": "error", "_pages": 0, "_error": str(exc)})

        # Images
        if imgs:
            sorted_imgs = sorted(imgs, key=lambda x: x[0].lower())
            if progress_cb:
                progress_cb(f"🖼️  Loading {len(sorted_imgs)} image(s) …")

            named = []
            for name, data in sorted_imgs:
                try:
                    named.append((name, self.load_image(data)))
                except Exception as exc:
                    results.append({"_source": name, "_status": "error", "_pages": 0,
                                    "_error": f"Cannot load: {exc}"})

            groups = self._group(named, progress_cb) if (auto_group and len(named) > 1) \
                else [(n, [i]) for n, i in named]

            for label, group_imgs in groups:
                if progress_cb:
                    progress_cb(f"🔍 Extracting: {label}")
                try:
                    inv = self.extract(group_imgs)
                    inv.update({"_source": label, "_status": "success", "_pages": len(group_imgs)})
                    results.append(inv)
                    if progress_cb:
                        progress_cb(f"✅ Done: {label}")
                    time.sleep(request_delay)
                except Exception as exc:
                    logger.error("%s failed: %s", label, exc)
                    results.append({"_source": label, "_status": "error",
                                    "_pages": len(group_imgs), "_error": str(exc)})

        return results


# ---------------------------------------------------------------------------
# Excel Exporter
# ---------------------------------------------------------------------------

class ExcelExporter:
    HDR_BG = "1F4E79"
    HDR_FG = "FFFFFF"
    ALT_BG = "EBF3FB"
    ERR_BG = "FFEBEE"
    ERR_FG = "C62828"

    # (Header label, data key, col width)
    SUMMARY_COLS = [
        ("Source File",      "_source",         30),
        ("Invoice #",        "invoice_number",   18),
        ("Invoice Date",     "invoice_date",     14),
        ("Due Date",         "due_date",         14),
        ("Currency",         "currency",         10),
        # From (Seller)
        ("From — Name",      "from_name",        28),
        ("From — Address",   "from_address",     38),
        ("From — GSTIN",     "from_gstin",       18),
        # To (Buyer)
        ("To — Name",        "to_name",          28),
        ("To — Address",     "to_address",       38),
        ("To — GSTIN",       "to_gstin",         18),
        # Financials
        ("Subtotal",         "subtotal",         14),
        ("Discount",         "discount",         12),
        ("CGST Rate",        "cgst_rate",        12),
        ("CGST Amount",      "cgst_amount",      14),
        ("SGST Rate",        "sgst_rate",        12),
        ("SGST Amount",      "sgst_amount",      14),
        ("IGST Rate",        "igst_rate",        12),
        ("IGST Amount",      "igst_amount",      14),
        ("Other Tax",        "other_tax_name",   16),
        ("Other Tax Amt",    "other_tax_amount", 14),
        ("Grand Total",      "grand_total",      14),
        ("Amount Paid",      "amount_paid",      14),
        ("Balance Due",      "balance_due",      14),
        ("Notes",            "notes",            35),
    ]

    LINE_COLS = [
        ("Source File", 30), ("Invoice #", 18),
        ("From",        25), ("To",        25),
        ("#",            5), ("Description", 42),
        ("Qty",         10), ("Unit Price",  14), ("Amount", 14),
    ]

    def _border(self):
        s = Side(style="thin", color="CCCCCC")
        return Border(left=s, right=s, top=s, bottom=s)

    def _hdr(self, cell):
        cell.fill = PatternFill("solid", fgColor=self.HDR_BG)
        cell.font = Font(color=self.HDR_FG, bold=True, size=10)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = self._border()

    def _data(self, cell, row_i: int, is_err: bool = False, is_num: bool = False):
        if is_err:
            cell.fill = PatternFill("solid", fgColor=self.ERR_BG)
            cell.font = Font(color=self.ERR_FG, size=10)
        else:
            if row_i % 2 == 0:
                cell.fill = PatternFill("solid", fgColor=self.ALT_BG)
            cell.font = Font(size=10)
        cell.alignment = Alignment(
            vertical="center", wrap_text=True,
            horizontal="right" if is_num else "left",
        )
        cell.border = self._border()
        if is_num and cell.value is not None:
            cell.number_format = "#,##0.00"

    def export(self, invoices: list) -> io.BytesIO:
        wb = Workbook()
        ws_sum = wb.active
        ws_sum.title = "Invoice Summary"
        ws_items = wb.create_sheet("Line Items")
        ws_log = wb.create_sheet("Processing Log")

        self._write_summary(ws_sum, invoices)
        self._write_line_items(ws_items, invoices)
        self._write_log(ws_log, invoices)

        buf = io.BytesIO()
        wb.save(buf)
        buf.seek(0)
        return buf

    def _write_summary(self, ws, invoices):
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(self.SUMMARY_COLS))}1"
        ws.row_dimensions[1].height = 40

        for ci, (hdr, _, w) in enumerate(self.SUMMARY_COLS, 1):
            self._hdr(ws.cell(row=1, column=ci, value=hdr))
            ws.column_dimensions[get_column_letter(ci)].width = w

        for ri, inv in enumerate(invoices, 2):
            is_err = inv.get("_status") == "error"
            ws.row_dimensions[ri].height = 22
            for ci, (_, key, _) in enumerate(self.SUMMARY_COLS, 1):
                val = inv.get(key)
                is_num = key in NUMERIC_FIELDS
                cell = ws.cell(row=ri, column=ci, value=val)
                self._data(cell, ri, is_err, is_num)

    def _write_line_items(self, ws, invoices):
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(self.LINE_COLS))}1"
        ws.row_dimensions[1].height = 40

        for ci, (hdr, w) in enumerate(self.LINE_COLS, 1):
            self._hdr(ws.cell(row=1, column=ci, value=hdr))
            ws.column_dimensions[get_column_letter(ci)].width = w

        ri = 2
        for inv in invoices:
            if inv.get("_status") == "error":
                continue
            for idx, item in enumerate(inv.get("line_items") or [], 1):
                row = [
                    inv.get("_source", ""), inv.get("invoice_number", ""),
                    inv.get("from_name", ""), inv.get("to_name", ""),
                    idx, item.get("description"),
                    item.get("quantity"), item.get("unit_price"), item.get("amount"),
                ]
                NUM = {7, 8, 9}
                for ci, val in enumerate(row, 1):
                    cell = ws.cell(row=ri, column=ci, value=val)
                    self._data(cell, ri, is_num=(ci in NUM))
                ws.row_dimensions[ri].height = 18
                ri += 1

    def _write_log(self, ws, invoices):
        ws.freeze_panes = "A2"
        hdrs = ["#", "Source File", "Pages", "Status",
                "Invoice #", "From", "To", "Grand Total", "Error"]
        widths = [5, 38, 7, 10, 18, 28, 28, 14, 50]

        for ci, (h, w) in enumerate(zip(hdrs, widths), 1):
            self._hdr(ws.cell(row=1, column=ci, value=h))
            ws.column_dimensions[get_column_letter(ci)].width = w

        for ri, inv in enumerate(invoices, 2):
            is_err = inv.get("_status") == "error"
            row = [
                ri - 1, inv.get("_source", ""), inv.get("_pages", ""),
                inv.get("_status", ""),
                inv.get("invoice_number", "") if not is_err else "",
                inv.get("from_name", "") if not is_err else "",
                inv.get("to_name", "") if not is_err else "",
                inv.get("grand_total") if not is_err else None,
                inv.get("_error", "") if is_err else "",
            ]
            for ci, val in enumerate(row, 1):
                cell = ws.cell(row=ri, column=ci, value=val)
                self._data(cell, ri, is_err, is_num=(ci == 8))
            ws.row_dimensions[ri].height = 20
