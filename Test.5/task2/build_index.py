from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_DIR,
    CHROMA_DISTANCE_SPACE,
    CHUNKS_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
)


def load_chunks() -> list[dict[str, Any]]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"未找到切片文件：{CHUNKS_PATH}，请先运行 clean_and_chunk.py")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_embedding_model() -> SentenceTransformer:
    print(f"加载本地嵌入模型：{EMBEDDING_MODEL_NAME}（CPU）...")
    t0 = time.perf_counter()
    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True)
    except Exception:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    print(f"模型加载完成，耗时 {time.perf_counter() - t0:.2f}s，维度={model.get_embedding_dimension()}")
    return model


def build_chroma_index(chunks: list[dict[str, Any]], model: SentenceTransformer) -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": CHROMA_DISTANCE_SPACE,
            "embedding_model": EMBEDDING_MODEL_NAME,
        },
    )

    # 按 doc_id 清理陈旧 ID 后再 upsert，保证重复建库幂等无残留
    by_doc_new_ids: dict[str, set[str]] = {}
    for ch in chunks:
        by_doc_new_ids.setdefault(ch["doc_id"], set()).add(ch["chunk_id"])

    for doc_id, new_ids in by_doc_new_ids.items():
        existing = collection.get(where={"doc_id": doc_id}, include=[])
        stale_ids = [cid for cid in existing["ids"] if cid not in new_ids]
        if stale_ids:
            collection.delete(ids=stale_ids)
            print(f"已清理 {doc_id} 陈旧片段 {len(stale_ids)} 条")

    # BGE 文档侧不加查询指令前缀，开启 L2 归一化
    texts = [ch["text"] for ch in chunks]
    t0 = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    print(f"已编码 {len(texts)} 条文档片段，耗时 {time.perf_counter() - t0:.2f}s")

    collection.upsert(
        ids=[ch["chunk_id"] for ch in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "chunk_id": ch["chunk_id"],
                "doc_id": ch["doc_id"],
                "title": ch["title"],
                "scope": ch["scope"],
                "locator": ch["locator"],
                "url": ch["url"],
            }
            for ch in chunks
        ],
    )
    print(f"已 upsert 写入 ChromaDB：{CHROMA_DIR}（集合：{COLLECTION_NAME}）")


def verify_persisted_index(spot_ids: tuple[str, str] = ("D1-09", "D2-25")) -> None:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    all_rows = collection.get(include=["metadatas"])
    doc_counts = Counter(m["doc_id"] for m in all_rows["metadatas"])
    url_map = {m["doc_id"]: (m["title"], m["url"]) for m in all_rows["metadatas"]}

    print("\n=== 重启持久化复核 ===")
    print(f"集合名：{COLLECTION_NAME} | 持久化总片段数：{collection.count()}")
    for doc_id in sorted(doc_counts):
        title, url = url_map[doc_id]
        print(f"  {doc_id}: {doc_counts[doc_id]:2d} 片 | {title} | {url}")

    print("\n=== 原文验收抽查（1 个电话片段 + 1 个带条件规章片段）===")
    spot = collection.get(ids=list(spot_ids), include=["documents", "metadatas"])
    for cid, doc, meta in zip(spot["ids"], spot["documents"], spot["metadatas"]):
        print(f"[{cid}] 标题：{meta['title']}")
        print(f"  适用范围：{meta['scope']}")
        print(f"  定位：{meta['locator']}")
        print(f"  来源：{meta['url']}")
        print(f"  正文：{doc}\n")


def main() -> None:
    chunks = load_chunks()
    model = load_embedding_model()
    build_chroma_index(chunks, model)
    build_chroma_index(chunks, model)  # 连跑两次验证幂等性
    verify_persisted_index()


if __name__ == "__main__":
    main()
