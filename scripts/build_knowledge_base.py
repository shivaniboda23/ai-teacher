import os
import json
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# =========================================
# CONFIG
# =========================================

DATA_FOLDER = "data"

EMBED_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120

# =========================================
# LOAD MODEL
# =========================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    EMBED_MODEL
)

print("Embedding model loaded")

# =========================================
# TEXT SPLITTER
# =========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

# =========================================
# LOOP THROUGH CLASSES
# =========================================

for class_name in os.listdir(DATA_FOLDER):

    class_path = os.path.join(
        DATA_FOLDER,
        class_name
    )

    if not os.path.isdir(class_path):
        continue

    # =====================================
    # LOOP SUBJECTS
    # =====================================

    for subject_name in os.listdir(class_path):

        subject_path = os.path.join(
            class_path,
            subject_name
        )

        if not os.path.isdir(subject_path):
            continue

        print(f"\n=================================")
        print(f"Processing {class_name} -> {subject_name}")
        print(f"=================================\n")

        all_chunks = []
        all_metadata = []

        # =================================
        # LOOP PDFs
        # =================================

        for file in os.listdir(subject_path):

            if not file.endswith(".pdf"):
                continue

            pdf_path = os.path.join(
                subject_path,
                file
            )

            print(f"Reading PDF: {file}")

            # =============================
            # READ PDF
            # =============================

            try:

                reader = PdfReader(pdf_path)

                full_text = ""

                for page in reader.pages:

                    try:
                        text = page.extract_text()

                        if text:
                            full_text += text + "\n"

                    except:
                        pass

                print("Text extracted")

            except Exception as e:

                print(f"Error reading PDF: {e}")
                continue

            # =============================
            # CHUNKING
            # =============================

            chunks = splitter.split_text(
                full_text
            )

            print(f"Chunks created: {len(chunks)}")

            # =============================
            # STORE CHUNKS
            # =============================

            for chunk in chunks:

                all_chunks.append(chunk)

                all_metadata.append({
                    "class": class_name,
                    "subject": subject_name,
                    "source_file": file
                })

        # =================================
        # SKIP EMPTY
        # =================================

        if len(all_chunks) == 0:

            print("No chunks found")
            continue

        # =================================
        # CREATE EMBEDDINGS
        # =================================

        print("\nCreating embeddings...")

        embeddings = embedding_model.encode(
            all_chunks,
            show_progress_bar=True
        )

        embeddings = np.array(
            embeddings
        ).astype("float32")

        # =================================
        # CREATE FAISS INDEX
        # =================================

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatL2(
            dimension
        )

        index.add(embeddings)

        print("FAISS index created")

        # =================================
        # SAVE PATH
        # =================================

        SAVE_PATH = f"vector_store/{class_name}_{subject_name}"

        os.makedirs(
            SAVE_PATH,
            exist_ok=True
        )

        # =================================
        # SAVE INDEX
        # =================================

        faiss.write_index(
            index,
            f"{SAVE_PATH}/index.faiss"
        )

        print("Index saved")

        # =================================
        # SAVE CHUNKS
        # =================================

        with open(
            f"{SAVE_PATH}/chunks.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                all_chunks,
                f,
                ensure_ascii=False,
                indent=4
            )

        print("Chunks saved")

        # =================================
        # SAVE METADATA
        # =================================

        with open(
            f"{SAVE_PATH}/metadata.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                all_metadata,
                f,
                ensure_ascii=False,
                indent=4
            )

        print("Metadata saved")

print("\nDONE BUILDING KNOWLEDGE BASE")