
from sklearn.metrics.pairwise import cosine_similarity

class SemanticCache:

    def __init__(self, threshold=0.85):

        self.cache = []
        self.threshold = threshold

        self.hit_count = 0
        self.miss_count = 0

    def lookup(self, embedding):

        for entry in self.cache:

            sim = cosine_similarity(
                embedding,
                entry["embedding"]
            )[0][0]

            if sim >= self.threshold:

                self.hit_count += 1

                return entry, sim

        self.miss_count += 1

        return None, None

    def store(self, query, embedding, result, cluster):

        self.cache.append({
            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        })

    def clear(self):

        self.cache = []
        self.hit_count = 0
        self.miss_count = 0

    def stats(self):

        total = len(self.cache)

        total_requests = self.hit_count + self.miss_count

        hit_rate = 0

        if total_requests > 0:
            hit_rate = self.hit_count / total_requests

        return {
            "total_entries": total,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }
