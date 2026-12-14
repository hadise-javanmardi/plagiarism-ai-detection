
from functools import lru_cache

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


@lru_cache(maxsize=1)
def get_semantic_model():
    """
    مدل شباهت معنایی را فقط هنگام نیاز بارگذاری می‌کند.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)
