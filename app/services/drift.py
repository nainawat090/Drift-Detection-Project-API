import numpy as np
from scipy.spatial.distance import cosine
from scipy.stats import entropy
from collections import Counter

def semantic_drift(hist_emb, curr_emb):
    size = min(len(hist_emb), len(curr_emb))
    return float(np.mean([
        cosine(hist_emb[i], curr_emb[i]) for i in range(size)
    ]))

def vocabulary_drift(hist_texts, curr_texts):
    def dist(texts):
        words = " ".join(texts).split()
        count = Counter(words)
        total = sum(count.values())
        return np.array([v / total for v in count.values()])

    return float(entropy(dist(hist_texts), dist(curr_texts)))

