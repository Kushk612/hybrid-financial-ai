import pandas as pd
from pypdf import PdfReader
import pdfplumber
from io import BytesIO

def extract_text_from_file(filename, content):
    if filename.endswith(".pdf"):
        return extract_pdf_text(content)
    elif filename.endswith(".csv"):
        return extract_csv_text(content)
    else:
        return "Unsupported file type"


def extract_pdf_text(content):
    # 🔹 First try: pypdf
    try:
        pdf = PdfReader(BytesIO(content))

        if pdf.is_encrypted:
            try:
                pdf.decrypt("")
            except Exception:
                return "PDF is encrypted and cannot be read"

        text = ""

        for page in pdf.pages:
            try:
                text += page.extract_text() or ""
            except Exception:
                continue

        if text.strip():
            return text

    except Exception as e:
        print(f"pypdf error: {e}")

    # 🔹 Fallback: pdfplumber
    try:
        text = ""
        with pdfplumber.open(BytesIO(content)) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""

        if text.strip():
            return text

    except Exception as e:
        print(f"pdfplumber error: {e}")

    return "Could not extract text from PDF"

def extract_csv_text(content):
    try:
        df = pd.read_csv(BytesIO(content))
        return df
    except Exception as e:
        return f"Error reading CSV: {str(e)}"