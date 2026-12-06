import uuid
from datetime import datetime

import chromadb
import ollama

EMBED_MODEL = "nomic-embed-text"
DUPLICATE_DISTANCE = 0.15 
RELEVANT_DISTANCE = 0.6 

_client = chromadb.PersistentClient(path="data/chroma")
_collection = _client.get_or_create_collection(
    name="long_term_memory",
    metadata={"hnsw:space": "cosine"},
)


def _embed(texts: list[str]) -> list[list[float]]:
    return ollama.embed(model=EMBED_MODEL, input=texts).embeddings


def search(query: str, k: int = 3, max_distance: float = RELEVANT_DISTANCE) -> list[dict]:
    if _collection.count() == 0 or not query.strip():
        return []
    res = _collection.query(
        query_embeddings=_embed([query]),
        n_results=min(k, _collection.count()),
    )
    items = []
    for doc, dist, meta, mid in zip(res["documents"][0], res["distances"][0], res["metadatas"][0], res["ids"][0]):
        if dist <= max_distance:
            items.append({"id": mid, "text": doc, "distance": round(dist, 3), **meta})
    return items


def save(text: str, mem_type: str = "fact") -> str:
    text = text.strip()
    if not text:
        return "Error: nothing to save."

    similar = search(text, k=1, max_distance=DUPLICATE_DISTANCE)
    if similar:
        _collection.update(ids=[similar[0]["id"]], documents=[text], embeddings=_embed([text]))
        return f"Updated existing memory: {text}"

    _collection.add(
        ids=[str(uuid.uuid4())],
        documents=[text],
        embeddings=_embed([text]),
        metadatas=[{"type": mem_type, "created_at": datetime.now().isoformat(timespec="seconds")}],
    )
    return f"Saved to memory: {text}"


def list_all() -> list[dict]:
    data = _collection.get()
    return [{"id": i, "text": d, **m} for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]


def delete(memory_id: str) -> None:
    _collection.delete(ids=[memory_id])


def clear() -> None:
    ids = _collection.get()["ids"]
    if ids:
        _collection.delete(ids=ids)