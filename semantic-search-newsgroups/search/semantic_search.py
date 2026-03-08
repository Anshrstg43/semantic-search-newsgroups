
def semantic_search(query_embedding, vector_store):
    results = vector_store.search(query_embedding, k=3)
    return results
