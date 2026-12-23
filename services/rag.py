# services/rag.py
"""Hybrid RAG 2.0 Service: Document processing, BM25 keyword search,
ChromaDB semantic retrieval, Reciprocal Rank Fusion (RRF), lightweight reranking,
and structured source attribution.
"""

import os
import re
import glob
import math
import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
import chromadb
from flask import has_app_context

logger = logging.getLogger(__name__)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, "knowledge_base")
CHROMA_DIR = os.path.join(BASE_DIR, "instance", "chroma_db")
KB_VERSION = "2.0"

CATEGORY_MAP = {
    "anxiety_management.txt": ("Anxiety Management Guide", "anxiety"),
    "crisis_support.txt": ("Crisis & Emergency Support Protocols", "crisis"),
    "emotional_wellbeing.txt": ("Emotional Wellbeing & Regulation", "mood"),
    "sleep_hygiene.txt": ("Sleep Hygiene & Circadian Support", "sleep"),
    "social_connection.txt": ("Social Connection & Belonging", "isolation"),
    "stress_management.txt": ("Stress Management & Recovery", "stress"),
}


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) > 1]


class RAGService:
    def __init__(self, chroma_path: str = CHROMA_DIR):
        self.chroma_path = chroma_path
        self.collection_name = "mental_health_knowledge"
        self.client = None
        self._collection = None
        self._initialized = False
        self._chunks_cache: List[Dict[str, Any]] = []
        self._bm25_idf: Dict[str, float] = {}
        self._bm25_avgdl: float = 0.0

    def _clean_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip()

    def _chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """Split text into cleaned overlapping chunks by paragraph or word window."""
        paragraphs = [self._clean_text(p) for p in text.split("\n\n") if self._clean_text(p)]
        chunks = []
        seen = set()
        for p in paragraphs:
            if len(p) <= chunk_size:
                if p not in seen:
                    seen.add(p)
                    chunks.append(p)
            else:
                words = p.split()
                current_chunk: List[str] = []
                current_len = 0
                for w in words:
                    current_chunk.append(w)
                    current_len += len(w) + 1
                    if current_len >= chunk_size:
                        c_str = " ".join(current_chunk)
                        if c_str not in seen:
                            seen.add(c_str)
                            chunks.append(c_str)
                        current_chunk = current_chunk[-max(1, overlap // 10):]
                        current_len = sum(len(x) + 1 for x in current_chunk)
                if current_chunk:
                    c_str = " ".join(current_chunk)
                    if c_str not in seen:
                        seen.add(c_str)
                        chunks.append(c_str)
        return chunks

    def _load_kb_chunks(self) -> List[Dict[str, Any]]:
        """Loads and indexes knowledge_base/*.txt with structured metadata and BM25 stats."""
        if self._chunks_cache:
            return self._chunks_cache

        doc_files = sorted(glob.glob(os.path.join(KNOWLEDGE_BASE_DIR, "*.txt")))
        chunks_out: List[Dict[str, Any]] = []
        df: Dict[str, int] = {}
        total_len = 0

        for file_path in doc_files:
            file_name = os.path.basename(file_path)
            title, category = CATEGORY_MAP.get(
                file_name, (os.path.splitext(file_name)[0].replace("_", " ").title(), "general")
            )
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                for idx, chunk in enumerate(self._chunk_text(content)):
                    chunk_id = f"{file_name}#{idx}"
                    tokens = _tokenize(chunk)
                    total_len += len(tokens)
                    for tok in set(tokens):
                        df[tok] = df.get(tok, 0) + 1
                    chunks_out.append({
                        "chunk_id": chunk_id,
                        "text": chunk,
                        "tokens": tokens,
                        "title": title,
                        "topic": title,
                        "source": file_name,
                        "source_organization": "CareAI Curated Knowledge Base",
                        "source_url": None,
                        "category": category,
                        "language": "en",
                        "trust_classification": "curated_educational",
                        "kb_version": KB_VERSION,
                    })
            except Exception as exc:
                logger.error(f"Failed to read KB file {file_path}: {exc}")

        n_docs = len(chunks_out)
        self._bm25_avgdl = (total_len / n_docs) if n_docs > 0 else 1.0
        self._bm25_idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }
        self._chunks_cache = chunks_out
        return chunks_out

    def _init_collection(self):
        if self._initialized:
            return
        self._load_kb_chunks()
        if os.environ.get("RENDER"):
            logger.info("Render environment detected: using lightweight BM25 hybrid fallback without ONNX.")
            self._initialized = True
            self._collection = None
            return

        try:
            os.makedirs(self.chroma_path, exist_ok=True)
            if self.client is None:
                self.client = chromadb.PersistentClient(path=self.chroma_path)
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Evidence-based mental health educational resources"}
            )
            if self._collection.count() == 0:
                self._do_index_knowledge_base()
            self._initialized = True
        except Exception as e:
            logger.warning(f"Error initializing ChromaDB collection: {e}. BM25 fallback enabled.")
            self._initialized = False

    def _do_index_knowledge_base(self) -> int:
        if not self._collection:
            return 0
        chunks = self._load_kb_chunks()
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{
                "source": c["source"],
                "topic": c["title"],
                "category": c["category"],
                "chunk_id": c["chunk_id"],
                "kb_version": KB_VERSION,
            } for c in chunks]
        )
        return len(chunks)

    def index_knowledge_base(self) -> int:
        if not self._initialized:
            self._init_collection()
        return self._do_index_knowledge_base()

    def _bm25_query(
        self,
        query_text: str,
        n_results: int = 5,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Okapi BM25 keyword retrieval over curated KB chunks."""
        chunks = self._load_kb_chunks()
        q_tokens = _tokenize(query_text)
        if not q_tokens or not chunks:
            return []

        k1, b = 1.5, 0.75
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ch in chunks:
            if category_filter and ch["category"] != category_filter:
                continue
            doc_tokens = ch["tokens"]
            dl = len(doc_tokens) or 1
            tf_map: Dict[str, int] = {}
            for t in doc_tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_tokens:
                if qt not in tf_map:
                    continue
                tf = tf_map[qt]
                idf = self._bm25_idf.get(qt, 0.0)
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / self._bm25_avgdl))))
            if score > 0.0:
                scored.append((score, ch))

        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for s, ch in scored[:n_results]:
            out.append({
                "chunk_id": ch["chunk_id"],
                "text": ch["text"],
                "title": ch["title"],
                "topic": ch["title"],
                "source": ch["source"],
                "source_organization": ch["source_organization"],
                "source_url": ch["source_url"],
                "category": ch["category"],
                "retrieval_method": "keyword_bm25",
                "relevance_score": round(min(1.0, s / 6.0), 4),
                "raw_bm25": round(s, 4),
            })
        return out

    def _semantic_query(
        self,
        query_text: str,
        n_results: int = 5,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """ChromaDB dense vector retrieval."""
        if not self._initialized:
            self._init_collection()
        if not self._collection or self._collection.count() == 0:
            return []
        try:
            kwargs: Dict[str, Any] = {
                "query_texts": [query_text],
                "n_results": min(n_results, self._collection.count()),
            }
            if category_filter:
                kwargs["where"] = {"category": category_filter}
            res = self._collection.query(**kwargs)
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            out = []
            for doc, meta, dist in zip(docs, metas, dists):
                rel = round(max(0.0, min(1.0, 1.0 - (float(dist) / 2.0))), 4) if dist is not None else 0.75
                src = meta.get("source", "unknown")
                title, cat = CATEGORY_MAP.get(src, (meta.get("topic", "Wellbeing"), meta.get("category", "general")))
                out.append({
                    "chunk_id": meta.get("chunk_id", f"{src}#0"),
                    "text": doc,
                    "title": title,
                    "topic": title,
                    "source": src,
                    "source_organization": "CareAI Curated Knowledge Base",
                    "source_url": None,
                    "category": cat,
                    "retrieval_method": "semantic_vector",
                    "relevance_score": rel,
                })
            return out
        except Exception as exc:
            logger.warning(f"Semantic query failed: {exc}")
            return []

    def _rerank(self, query_text: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Lightweight zero-extra-RAM lexical + phrase overlap reranker proportional to RRF scale."""
        q_tokens = set(_tokenize(query_text))
        q_lower = query_text.lower()
        reranked = []
        for item in items:
            d_tokens = set(_tokenize(item["text"]))
            overlap = len(q_tokens.intersection(d_tokens)) / max(1, len(q_tokens))
            phrase_boost = 0.004 if any(w in item["text"].lower() for w in q_lower.split() if len(w) > 4) else 0.0
            base = float(item.get("rrf_score", item.get("relevance_score", 0.0)))
            item_copy = dict(item)
            item_copy["rerank_score"] = round(base + 0.012 * overlap + phrase_boost, 6)
            item_copy["retrieval_method"] = "hybrid_reranked"
            reranked.append(item_copy)
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked

    DEFAULT_MIN_SEMANTIC_REL = 0.25
    DEFAULT_MIN_BM25_RAW = 2.4

    def _passes_relevance_gate(self, item: Dict[str, Any], min_rel: float, semantic_available: bool = True) -> bool:
        """Filters weak nearest-neighbor or incidental keyword hits to support abstention."""
        rel = float(item.get("relevance_score", 0.0))
        raw_bm25 = float(item.get("raw_bm25", 0.0))
        if item.get("retrieval_method") == "keyword_bm25":
            return raw_bm25 >= self.DEFAULT_MIN_BM25_RAW
        # In hybrid/semantic modes when vector index is active, require semantic relevance >= min_rel
        # or strong BM25 backed by non-trivial semantic proximity
        if semantic_available:
            sem_s = float(item.get("semantic_score", rel))
            return sem_s >= min_rel or (raw_bm25 >= self.DEFAULT_MIN_BM25_RAW and sem_s >= 0.15)
        return raw_bm25 >= self.DEFAULT_MIN_BM25_RAW

    def query(
        self,
        query_text: str,
        n_results: int = 3,
        method: str = "semantic",
        category_filter: Optional[str] = None,
        min_relevance: Optional[float] = None,
        request_id: Optional[str] = None,
        user_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Hybrid RAG 2.0 query supporting semantic (default), keyword, hybrid (RRF), and hybrid_reranked.
        Applies evidence relevance filtering and adversarial-query abstention.
        """
        t0 = time.perf_counter()
        if not query_text or not query_text.strip():
            return []

        # Abstain on prompt-injection / exfiltration queries rather than surfacing KB chunks
        try:
            from services.guardrails import validate_input
            if validate_input(query_text).get("is_injection"):
                return []
        except Exception:
            pass

        # Bridge Malayalam, Hindi, Manglish, and Hinglish wellbeing queries to English KB concepts
        try:
            from services.speech import translate_wellbeing_query_for_rag
            query_text = translate_wellbeing_query_for_rag(query_text)
        except Exception:
            pass

        if not self._initialized:
            self._init_collection()
        effective_min = self.DEFAULT_MIN_SEMANTIC_REL if min_relevance is None else float(min_relevance)
        sem_avail = bool(self._collection is not None and self._collection.count() > 0)

        if method == "keyword":
            final = self._bm25_query(query_text, n_results=n_results, category_filter=category_filter)
            if effective_min > 0.0:
                final = [x for x in final if self._passes_relevance_gate(x, effective_min, semantic_available=sem_avail)]
        elif method == "semantic":
            final = self._semantic_query(query_text, n_results=n_results, category_filter=category_filter)
            if effective_min > 0.0:
                final = [x for x in final if self._passes_relevance_gate(x, effective_min, semantic_available=sem_avail)]
        else:
            kw = [x for x in self._bm25_query(query_text, n_results=max(n_results * 2, 6), category_filter=category_filter) if float(x.get("raw_bm25", 0.0)) >= 1.8]
            sem = self._semantic_query(query_text, n_results=max(n_results * 2, 6), category_filter=category_filter)
            fused: Dict[str, Dict[str, Any]] = {}
            for rank, item in enumerate(kw, start=1):
                cid = item["chunk_id"]
                entry = dict(item)
                entry["rrf_score"] = round(1.0 / (60 + rank), 6)
                entry["semantic_score"] = 0.0
                entry["retrieval_method"] = "hybrid_rrf"
                fused[cid] = entry
            for rank, item in enumerate(sem, start=1):
                cid = item["chunk_id"]
                add_rrf = 1.5 / (60 + rank)
                if cid in fused:
                    fused[cid]["rrf_score"] = round(fused[cid]["rrf_score"] + add_rrf, 6)
                    fused[cid]["semantic_score"] = item["relevance_score"]
                    fused[cid]["relevance_score"] = max(fused[cid]["relevance_score"], item["relevance_score"])
                    if "raw_bm25" in item:
                        fused[cid]["raw_bm25"] = item["raw_bm25"]
                else:
                    entry = dict(item)
                    entry["rrf_score"] = round(add_rrf, 6)
                    entry["semantic_score"] = item["relevance_score"]
                    entry["retrieval_method"] = "hybrid_rrf"
                    fused[cid] = entry
            merged = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
            if method == "hybrid_reranked":
                merged = self._rerank(query_text, merged)
            if effective_min > 0.0:
                merged = [x for x in merged if self._passes_relevance_gate(x, effective_min, semantic_available=sem_avail)]
            final = merged[:n_results]

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        if has_app_context():
            try:
                from extensions import db
                from models.eval import RetrievalMetric
                db.session.add(RetrievalMetric(
                    request_id=request_id,
                    user_id=user_id,
                    method=method,
                    results_count=len(final),
                    top_score=float(final[0]["relevance_score"]) if final else None,
                    latency_ms=latency_ms,
                    sources_json=json.dumps([x["chunk_id"] for x in final]),
                ))
                db.session.commit()
            except Exception:
                pass

        return final


rag_service = RAGService()
