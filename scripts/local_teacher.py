import json
import faiss
import numpy as np
import ollama

from sentence_transformers import SentenceTransformer

# -----------------------------------
# LOAD VECTOR DATABASE
# -----------------------------------

print("Loading vector database...")

index = faiss.read_index("vector_store/index.faiss")

# -----------------------------------
# LOAD METADATA + CHUNKS
# -----------------------------------

with open("vector_store/metadata.json", "r", encoding="utf-8") as f:
    data = json.load(f)

chunks = data["chunks"]
metadata = data["metadata"]

# -----------------------------------
# LOAD EMBEDDING MODEL
# -----------------------------------

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------------
# ASK QUESTION
# -----------------------------------

query = input("\nAsk your question: ")

# -----------------------------------
# EMBED QUESTION
# -----------------------------------

query_embedding = embedding_model.encode([query])

# -----------------------------------
# SEARCH VECTOR DATABASE
# -----------------------------------

D, I = index.search(np.array(query_embedding).astype("float32"), k=3)

# -----------------------------------
# BUILD CONTEXT
# -----------------------------------

context = ""

print("\nRetrieved Sources:\n")

for idx in I[0]:

    print(metadata[idx])

    print()

    context += chunks[idx] + "\n"

# -----------------------------------
# PROMPT
# -----------------------------------

prompt = f"""
You are an NCERT school teacher.

Answer ONLY using the textbook context.

Rules:
- Keep answer short and clear.
- Use simple student-friendly language.
- Do not add unrelated information.
- Do not create extra topics.
- If answer is not found, say:
  "This topic is not clearly available in the textbook."

TEXTBOOK CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

# -----------------------------------
# ASK OLLAMA
# -----------------------------------

response = ollama.chat(
    model="phi3",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# -----------------------------------
# FINAL ANSWER
# -----------------------------------

print("\nAI TEACHER ANSWER:\n")

print(response["message"]["content"])