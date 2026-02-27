"""
Invoice → Excel Extractor
Streamlit application — bulk invoice processing powered by Google Gemini.
"""

import os
import time
import traceback

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from core import ExcelExporter, InvoiceExtractor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL = "gemini-2.5-flash"
SUPPORTED_TYPES = ["pdf", "jpg", "jpeg", "png", "tiff", "tif", "bmp", "webp"]

# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Invoice → Excel", page_icon="📊", layout="wide")

st.markdown("""
<style>
#MainMenu {visibility:hidden;} footer {visibility:hidden;}
.block-container {padding-top:3.5rem;}
.app-title {font-size:2rem;font-weight:800;color:#1F4E79;}
.app-sub   {font-size:1rem;color:#555;margin-bottom:1.5rem;}
.card {background:#f0f7ff;border-radius:10px;padding:1rem;text-align:center;border:1px solid #d0e8ff;}
.card-num {font-size:2rem;font-weight:700;color:#1F4E79;}
.card-lbl {font-size:0.8rem;color:#666;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_api_key() -> str:
    try:
        k = st.secrets.get("GEMINI_API_KEY", "")
        if k:
            return k
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


def fmt_bytes(n: int) -> str:
    return f"{n/1024:.1f} KB" if n < 1024**2 else f"{n/1024**2:.1f} MB"


# ---------------------------------------------------------------------------
# Build DataFrames for display
# ---------------------------------------------------------------------------

SUMMARY_COLS = [
    ("Source File",    "_source"),
    ("Invoice #",      "invoice_number"),
    ("Invoice Date",   "invoice_date"),
    ("Due Date",       "due_date"),
    ("Currency",       "currency"),
    ("From — Name",    "from_name"),
    ("From — Address", "from_address"),
    ("From — GSTIN",   "from_gstin"),
    ("To — Name",      "to_name"),
    ("To — Address",   "to_address"),
    ("To — GSTIN",     "to_gstin"),
    ("Subtotal",       "subtotal"),
    ("Discount",       "discount"),
    ("CGST Rate",      "cgst_rate"),
    ("CGST Amount",    "cgst_amount"),
    ("SGST Rate",      "sgst_rate"),
    ("SGST Amount",    "sgst_amount"),
    ("IGST Rate",      "igst_rate"),
    ("IGST Amount",    "igst_amount"),
    ("Other Tax",      "other_tax_name"),
    ("Other Tax Amt",  "other_tax_amount"),
    ("Grand Total",    "grand_total"),
    ("Amount Paid",    "amount_paid"),
    ("Balance Due",    "balance_due"),
    ("Notes",          "notes"),
]


def to_summary_df(invoices):
    return pd.DataFrame([
        {label: inv.get(key) for label, key in SUMMARY_COLS}
        for inv in invoices
    ])


def to_items_df(invoices):
    rows = []
    for inv in invoices:
        for i, item in enumerate(inv.get("line_items") or [], 1):
            rows.append({
                "Invoice #":   inv.get("invoice_number", ""),
                "From":        inv.get("from_name", ""),
                "To":          inv.get("to_name", ""),
                "#":           i,
                "Description": item.get("description"),
                "Qty":         item.get("quantity"),
                "Unit Price":  item.get("unit_price"),
                "Amount":      item.get("amount"),
            })
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def sidebar() -> tuple:
    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        api_key = get_api_key()
        if api_key:
            st.success("✅ Gemini API key loaded")
        else:
            raw = st.text_input("Gemini API Key", type="password", placeholder="AIza...")
            if raw:
                st.session_state["api_key"] = raw
                api_key = raw

        st.divider()
        auto_group = st.toggle(
            "Auto-detect multi-page image sequences", value=True,
            help="Consecutive images are checked to see if they are pages of the same invoice. PDFs handle this automatically.",
        )

        st.divider()
        with st.expander("ℹ️ How it works"):
            st.markdown("""
            1. Upload invoice files (PDF or images, bulk)
            2. PDFs → all pages sent together as one invoice
            3. Images → sorted alphabetically, auto-grouped if consecutive pages
            4. Gemini AI extracts every field (temp=0, no guessing)
            5. Preview data on screen, then download Excel
            """)

    return api_key, auto_group


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------


def run(uploaded_files, api_key, auto_group):
    files_data = [(f.name, f.getvalue()) for f in uploaded_files]
    logs = []

    status = st.status("⏳ Processing — please wait …", expanded=True, state="running")

    def cb(msg):
        logs.append(msg)
        status.write(msg)

    try:
        extractor = InvoiceExtractor(api_key=api_key, model_name=MODEL)
        exporter = ExcelExporter()
        invoices = extractor.process_files(files_data, auto_group=auto_group,
                                           request_delay=1.0, progress_cb=cb)
        status.update(label=f"✅ Done — {len(invoices)} invoice(s) processed",
                      state="complete", expanded=False)
    except Exception as exc:
        status.update(label="❌ Failed", state="error", expanded=True)
        st.error(str(exc))
        with st.expander("Traceback"):
            st.code(traceback.format_exc())
        return

    success = [i for i in invoices if i.get("_status") == "success"]
    errors  = [i for i in invoices if i.get("_status") == "error"]

    # Metrics
    total_items = sum(len(i.get("line_items") or []) for i in success)
    cols = st.columns(4)
    for col, num, lbl, color in [
        (cols[0], len(invoices), "Total",       "#1F4E79"),
        (cols[1], len(success),  "Successful",  "#2e7d32"),
        (cols[2], len(errors),   "Failed",      "#c62828"),
        (cols[3], total_items,   "Line Items",  "#1F4E79"),
    ]:
        col.markdown(
            f'<div class="card"><div class="card-num" style="color:{color}">{num}</div>'
            f'<div class="card-lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Errors
    if errors:
        with st.expander(f"⚠️ {len(errors)} error(s)"):
            for inv in errors:
                st.error(f"**{inv['_source']}** — {inv.get('_error', '?')}")

    if not success:
        return

    # ----- Data preview (tabs) -----
    st.subheader("📋 Extracted Data")
    tab1, tab2 = st.tabs(["📊 Invoice Summary", "📦 Line Items"])

    with tab1:
        st.dataframe(to_summary_df(success), use_container_width=True, hide_index=True)

    with tab2:
        df = to_items_df(success)
        if df.empty:
            st.info("No line items found.")
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)

    # ----- Per-invoice cards -----
    st.subheader("🔍 Invoice Details")
    for i, inv in enumerate(success, 1):
        num   = inv.get("invoice_number") or f"Invoice {i}"
        frm   = inv.get("from_name") or "—"
        to    = inv.get("to_name") or "—"
        total = inv.get("grand_total")
        total_s = f"  ·  Grand Total: {total:,.2f}" if isinstance(total, (int, float)) else ""

        with st.expander(f"{num}  |  {frm}  →  {to}{total_s}", expanded=(len(success) == 1)):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("**Invoice Info**")
                for label, key in [
                    ("Invoice #",    "invoice_number"),
                    ("Date",         "invoice_date"),
                    ("Due Date",     "due_date"),
                    ("Currency",     "currency"),
                ]:
                    v = inv.get(key)
                    if v:
                        st.markdown(f"- **{label}:** {v}")

                st.markdown("**From (Seller)**")
                for label, key in [
                    ("Name",    "from_name"),
                    ("Address", "from_address"),
                    ("GSTIN",   "from_gstin"),
                ]:
                    v = inv.get(key)
                    if v:
                        st.markdown(f"- **{label}:** {v}")

                st.markdown("**To (Buyer)**")
                for label, key in [
                    ("Name",    "to_name"),
                    ("Address", "to_address"),
                    ("GSTIN",   "to_gstin"),
                ]:
                    v = inv.get(key)
                    if v:
                        st.markdown(f"- **{label}:** {v}")

            with c2:
                st.markdown("**Tax Breakdown**")
                tax_fields = [
                    ("CGST Rate",      "cgst_rate"),
                    ("CGST Amount",    "cgst_amount"),
                    ("SGST Rate",      "sgst_rate"),
                    ("SGST Amount",    "sgst_amount"),
                    ("IGST Rate",      "igst_rate"),
                    ("IGST Amount",    "igst_amount"),
                    ("Other Tax",      "other_tax_name"),
                    ("Other Tax Amt",  "other_tax_amount"),
                ]
                any_tax = False
                for label, key in tax_fields:
                    v = inv.get(key)
                    if v is not None:
                        any_tax = True
                        fmt = f"{v:,.2f}" if isinstance(v, float) else str(v)
                        st.markdown(f"- **{label}:** {fmt}")
                if not any_tax:
                    st.markdown("_No tax info found_")

            with c3:
                st.markdown("**Amounts**")
                money_fields = [
                    ("Subtotal",     "subtotal"),
                    ("Discount",     "discount"),
                    ("Grand Total",  "grand_total"),
                    ("Amount Paid",  "amount_paid"),
                    ("Balance Due",  "balance_due"),
                ]
                for label, key in money_fields:
                    v = inv.get(key)
                    if v is not None:
                        st.markdown(f"- **{label}:** {v:,.2f}")
                if inv.get("notes"):
                    st.markdown(f"**Notes:** {inv['notes']}")

            # Line items table
            items = inv.get("line_items") or []
            if items:
                st.markdown(f"**Line Items ({len(items)})**")
                df = pd.DataFrame(items)
                df.insert(0, "#", range(1, len(df) + 1))
                st.dataframe(df, use_container_width=True, hide_index=True)

    # ----- Download -----
    st.divider()
    try:
        buf = exporter.export(invoices)
        fname = f"invoices_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"
        st.download_button(
            "⬇️  Download Excel",
            data=buf, file_name=fname,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary", use_container_width=True,
        )
        st.caption("Excel: **Invoice Summary** · **Line Items** · **Processing Log**")
    except Exception as exc:
        st.error(f"Excel error: {exc}")

    with st.expander("📜 Processing log"):
        st.code("\n".join(logs), language=None)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    st.markdown('<div class="app-title">📄 Invoice → Excel</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-sub">Upload invoices · AI extracts key fields · Preview & download Excel</div>',
                unsafe_allow_html=True)

    api_key, auto_group = sidebar()

    if not api_key:
        st.warning("⚠️ Enter your Gemini API key in the sidebar.")
        st.stop()

    uploaded = st.file_uploader(
        "Drop invoice files here", type=SUPPORTED_TYPES,
        accept_multiple_files=True, label_visibility="collapsed",
    )

    if not uploaded:
        st.markdown("""
        <div style="text-align:center;padding:3rem;background:#f8f9fb;
            border-radius:12px;border:2px dashed #c8d8ea;margin-top:1rem;">
            <div style="font-size:3rem;">📂</div>
            <div style="font-size:1rem;color:#444;margin-top:0.5rem;font-weight:600;">
                Upload invoice files to get started
            </div>
            <div style="font-size:0.85rem;color:#888;margin-top:0.25rem;">
                PDF, JPG, PNG, TIFF, BMP, WebP
            </div>
        </div>""", unsafe_allow_html=True)
        return

    pdfs = [f for f in uploaded if f.name.lower().endswith(".pdf")]
    imgs = [f for f in uploaded if not f.name.lower().endswith(".pdf")]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Files", len(uploaded))
    c2.metric("PDFs", len(pdfs))
    c3.metric("Images", len(imgs))
    c4.metric("Size", fmt_bytes(sum(len(f.getvalue()) for f in uploaded)))

    with st.expander(f"📋 Files ({len(uploaded)})"):
        for f in uploaded:
            icon = "📄" if f.name.lower().endswith(".pdf") else "🖼️"
            st.markdown(f"- {icon} `{f.name}` — *{fmt_bytes(len(f.getvalue()))}*")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button(f"🚀 Extract {len(uploaded)} Invoice(s)", type="primary", use_container_width=True):
        run(uploaded, api_key, auto_group)


if __name__ == "__main__":
    main()
