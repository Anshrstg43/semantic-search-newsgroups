
import faiss
import numpy as np

class VectorStore:

    def __init__(self, dimension):
        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []

    def add(self, embeddings, docs):
        self.index.add(np.array(embeddings))
        self.documents.extend(docs)

    def search(self, embedding, k=5):

        if len(embedding.shape) == 1:
            embedding = embedding.reshape(1,-1)

        distances, indices = self.index.search(embedding, k)

        results = []
        for idx in indices[0]:
            results.append(self.documents[idx])

        return results
