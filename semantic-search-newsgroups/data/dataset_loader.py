
from sklearn.datasets import fetch_20newsgroups

def load_dataset():
    dataset = fetch_20newsgroups(remove=("headers","footers","quotes"))
    documents = dataset.data
    documents = [d for d in documents if len(d.strip()) > 50]
    return documents
