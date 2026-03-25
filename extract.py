from pypdf import PdfReader

reader = PdfReader("Atom.pdf")
text=""
for page in reader.pages:
    text+=page.extract_text()