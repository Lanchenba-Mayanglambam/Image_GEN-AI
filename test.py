from pypdf import PdfReader
from PIL import UnidentifiedImageError
reader = PdfReader("sample_pdf/sample_data_2_pages.pdf")
for page in reader.pages:
    text = page.extract_text()
    print(text)