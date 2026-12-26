
from functools import lru_cache

from ml_engine.inference.intelligence_engine import (
    TraceGuardIntelligenceEngine,
)


@lru_cache(maxsize=1)
def get_intelligence_engine():
    return TraceGuardIntelligenceEngine()
