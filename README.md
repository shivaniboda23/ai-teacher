# 🎓 NCERT AI Teacher

An AI-powered learning assistant for Indian school students built using Retrieval-Augmented Generation (RAG).

## 🚀 Live Demo

https://ncert-ai-teacher.streamlit.app

## 📂 GitHub Repository

https://github.com/shivaniboda23/ai-teacher

---

## Features

✅ Curriculum-aware question answering

✅ Hybrid Search (FAISS + BM25)

✅ Chat history management

✅ Subject-wise knowledge retrieval

✅ Fast responses using Groq LLM

✅ Streamlit-based user interface

---

## Tech Stack

- Python
- Streamlit
- FAISS
- BM25
- Sentence Transformers
- Groq LLM
- SQLite

---

## Project Architecture

User Question
↓
BM25 Search
↓
FAISS Vector Search
↓
Context Retrieval
↓
Groq LLM
↓
AI Generated Answer

---

## Folder Structure

project/
├── app.py
├── database.py
├── data/
├── vector_store/
├── scripts/
└── requirements.txt

---

## Future Improvements

- Quiz Generation
- Progress Tracking
- Multi-language Support
- Voice Interaction
- Chapter Source Citations

---

## Author

Shivani Boda
