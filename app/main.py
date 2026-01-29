from fastapi import FastAPI
import pandas as pd
from pathlib import Path

from .schemas import DriftRequest, DriftResponse
from .services.preprocess import clean_text
from .services.embeddings import get_embeddings
from .services.drift import semantic_drift, vocabulary_drift
from .services.clustering import detect_new_intents

app = FastAPI(title="Intent Drift Detection REST API")

# ---------- Safe path handling ----------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "historical_queries.csv"

# Load historical data once
hist_df = pd.read_csv(DATA_PATH)
historical_queries = [clean_text(q) for q in hist_df["query"]]
historical_embeddings = get_embeddings(historical_queries)

@app.post("/detect-drift", response_model=DriftResponse)
def detect_drift(request: DriftRequest):

    current_clean = [clean_text(q) for q in request.current_queries]
    current_embeddings = get_embeddings(current_clean)

    sem_drift = semantic_drift(historical_embeddings, current_embeddings)
    vocab_drift = vocabulary_drift(historical_queries, current_clean)
    clusters = detect_new_intents(current_embeddings)

    retrain = sem_drift > 0.3 or vocab_drift > 0.5

    return DriftResponse(
        semantic_drift=sem_drift,
        vocabulary_drift=vocab_drift,
        new_intent_clusters=clusters,
        retrain_required=retrain
    )
