from pydantic import BaseModel
from typing import List

class DriftRequest(BaseModel):
    current_queries: List[str]

class DriftResponse(BaseModel):
    semantic_drift: float
    vocabulary_drift: float
    new_intent_clusters: int
    retrain_required: bool
