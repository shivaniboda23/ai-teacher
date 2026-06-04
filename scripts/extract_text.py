import fitz
import os

# -----------------------------
# PDF PATH
# -----------------------------

pdf_path = "data/class6/science/chap3.pdf"

# -----------------------------
# OPEN PDF
# -----------------------------

doc = fitz.open(pdf_path)

# -----------------------------
# EXTRACT TEXT
# -----------------------------

text = ""

for page in doc:
    text += page.get_text()

# -----------------------------
# SAVE EXTRACTED TEXT
# -----------------------------

output_path = "output.txt"

with open(output_path, "w", encoding="utf-8") as f:
    f.write(text)

print("Text extracted successfully!")
print(f"Saved to: {output_path}")