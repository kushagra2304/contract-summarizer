import PyPDF2

def extract_text(uploaded):
    reader=PyPDF2.PdfReader(uploaded)
    text=""
    for page in reader.pages:
        text+=page.extract_text() or ""
    return text.strip()
