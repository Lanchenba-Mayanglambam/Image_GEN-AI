from pypdf import PdfReader
from PIL import Image
from pytesseract import pytesseract
from pathlib import Path

path=Path("sample_pdf/sample_data_2_pages.pdf")
output_folder = Path("Output/images")
output_folder.mkdir(parents=True, exist_ok=True)

reader = PdfReader(path)
print(f"Number of pages in the pdf : {len(reader.pages)}")   
print(f"Extracting images from {path} and saving to {output_folder}")

with open(path, "w", encoding="utf-8") as file:
    for page in reader.pages:
       for images in page.images:
           text = pytesseract.image_to_string(images)
           print(text)  
           file.write(text) 

print("Done")