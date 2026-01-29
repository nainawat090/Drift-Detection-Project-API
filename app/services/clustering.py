from sklearn.cluster import KMeans

def detect_new_intents(embeddings, k=2):
    labels = KMeans(n_clusters=k, random_state=42).fit_predict(embeddings)
    return len(set(labels))
