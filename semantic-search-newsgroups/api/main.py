
from fastapi import FastAPI
from pydantic import BaseModel

from data.dataset_loader import load_dataset
from embeddings.embedding_model import embed_text
from embeddings.vector_store import VectorStore
from clustering.fuzzy_clustering import FuzzyCluster
from cache.semantic_cache import SemanticCache
from search.semantic_search import semantic_search

app = FastAPI()

print("Loading dataset...")
documents = load_dataset()

print("Embedding documents...")
doc_embeddings = embed_text(documents)

dimension = len(doc_embeddings[0])

vector_store = VectorStore(dimension)
vector_store.add(doc_embeddings, documents)

print("Running clustering...")
cluster_model = FuzzyCluster(10)
cluster_model.fit(doc_embeddings)

cache = SemanticCache()


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_api(req: QueryRequest):

    query = req.query

    query_embedding = embed_text(query)

    cache_entry, score = cache.lookup(query_embedding)

    if cache_entry:

        return {
            "query": query,
            "cache_hit": True,
            "matched_query": cache_entry["query"],
            "similarity_score": float(score),
            "result": cache_entry["result"],
            "dominant_cluster": cache_entry["cluster"]
        }

    results = semantic_search(query_embedding, vector_store)

    cluster = cluster_model.get_dominant_cluster(query_embedding[0])

    cache.store(query, query_embedding, results, cluster)

    return {
        "query": query,
        "cache_hit": False,
        "result": results,
        "dominant_cluster": cluster
    }


@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared"}
