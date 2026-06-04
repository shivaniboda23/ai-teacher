from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -----------------------------
# LOAD VECTOR DATABASE
# -----------------------------

index = faiss.read_index("vector_store/index.faiss")

# -----------------------------
# LOAD CHUNKS
# -----------------------------

with open("vector_store/chunks.txt", "r", encoding="utf-8") as f:
    data = f.read()

chunks = data.split("\n---CHUNK---\n")

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# ASK QUESTION
# -----------------------------

question = input("Ask your question: ")

# Convert question to embedding
question_embedding = model.encode([question])

# -----------------------------
# SEARCH SIMILAR CHUNKS
# -----------------------------

D, I = index.search(np.array(question_embedding), k=3)

print("\nMOST RELEVANT TEXT:\n")

for idx in I[0]:
    print(chunks[idx])
    print("\n------------------\n")