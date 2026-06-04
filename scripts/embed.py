from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# -----------------------------
# LOAD EXTRACTED TEXT
# -----------------------------

with open("output.txt", "r", encoding="utf-8") as f:
    text = f.read()

# -----------------------------
# CHUNK TEXT
# -----------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

print("Total chunks:", len(chunks))

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------

embeddings = model.encode(chunks)

# -----------------------------
# CREATE FAISS INDEX
# -----------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

# -----------------------------
# SAVE VECTOR DATABASE
# -----------------------------

os.makedirs("vector_store", exist_ok=True)

faiss.write_index(index, "vector_store/index.faiss")

# Save chunks separately
with open("vector_store/chunks.txt", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(chunk.replace("\n", " ") + "\n---CHUNK---\n")

print("FAISS vector database created successfully!")