
# Semantic Search with Fuzzy Clustering and Semantic Cache

AI & ML Engineer Assignment – Trademarkia

This project implements a lightweight semantic search system on the 20 Newsgroups dataset.

Features:
- Sentence Transformer embeddings
- FAISS vector database
- Fuzzy clustering
- Custom semantic cache
- FastAPI service

## Run the project

Create virtual environment

python -m venv venv

Activate (Mac/Linux)
source venv/bin/activate

Activate (Windows)
venv\Scripts\activate

Install dependencies

pip install -r requirements.txt

Run server

uvicorn api.main:app --reload

Open API docs:
http://127.0.0.1:8000/docs
