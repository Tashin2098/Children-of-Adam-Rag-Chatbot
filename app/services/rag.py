import asyncio
import faiss
import numpy as np
import PyPDF2
import os
import pickle
import re
from typing import List, Dict, Optional
import logging
from collections import OrderedDict

from openai import AsyncOpenAI
from app.config import settings

logger = logging.getLogger(__name__)

async_client = AsyncOpenAI(api_key=settings.openai_api_key)


# -----------------------------------------------------
# Simple LRU Cache (for query embedding caching)
# -----------------------------------------------------
class _LRUCache:
    def __init__(self, maxsize: int = 512):
        self.maxsize = maxsize
        self._d = OrderedDict()

    def get(self, key):
        if key not in self._d:
            return None
        self._d.move_to_end(key)
        return self._d[key]

    def set(self, key, val):
        self._d[key] = val
        self._d.move_to_end(key)
        if len(self._d) > self.maxsize:
            self._d.popitem(last=False)


# -----------------------------------------------------
# RAG Processor
# -----------------------------------------------------
class RAGProcessor:
    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []
        self.index_path = settings.faiss_index_path
        self.meta_path = f"{self.index_path}.meta.pkl"
        self._query_cache = _LRUCache(maxsize=512)
        self._load_index()

    # -----------------------------------------------------
    # Text Cleaning
    # -----------------------------------------------------
    def _clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    # -----------------------------------------------------
    # Smart Sentence-Based Chunking
    # -----------------------------------------------------
    def _chunk_text(self, text: str) -> List[str]:
        """
        Sentence-aware chunking.
        Groups sentences until token/char threshold reached.
        Much better semantic retrieval.
        """
        text = (text or "").strip()
        if not text:
            return []

        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_length + len(sentence) > settings.chunk_size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_length = len(sentence)
            else:
                current_chunk.append(sentence)
                current_length += len(sentence)

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    # -----------------------------------------------------
    # Async Embedding Batching
    # -----------------------------------------------------
    async def _encode_texts_async(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([])

        embeddings = []
        batch_size = 64

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            resp = await async_client.embeddings.create(
                input=batch,
                model=settings.embedding_model,
            )

            batch_emb = np.array(
                [r.embedding for r in resp.data],
                dtype=np.float32,
            )
            embeddings.append(batch_emb)

        return np.vstack(embeddings) if embeddings else np.array([])

    # -----------------------------------------------------
    # Build FAISS Index
    # -----------------------------------------------------
    def build_index(self, pdf_path: str) -> bool:
        try:
            logger.info(f"Building FAISS index from {pdf_path}")

            reader = PyPDF2.PdfReader(pdf_path)
            all_chunks = []
            meta = []

            for page_idx, page in enumerate(reader.pages):
                raw = page.extract_text() or ""
                clean = self._clean_text(raw)

                if not clean:
                    continue

                chunks = self._chunk_text(clean)

                for i, ch in enumerate(chunks):
                    all_chunks.append(ch)
                    meta.append({
                        "page": page_idx + 1,
                        "chunk_idx": i,
                        "content": ch,
                    })

            if not all_chunks:
                logger.error("No valid chunks found")
                return False

            embeddings = asyncio.run(self._encode_texts_async(all_chunks))
            if embeddings.size == 0:
                logger.error("No embeddings generated")
                return False

            embeddings = embeddings.astype(np.float32)
            faiss.normalize_L2(embeddings)

            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)

            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
            faiss.write_index(index, f"{self.index_path}.index")

            with open(self.meta_path, "wb") as f:
                pickle.dump(meta, f)

            self.index = index
            self.metadata = meta

            logger.info(f"✅ Index built: {len(meta)} chunks, dim={dim}")
            return True

        except Exception as e:
            logger.error(f"Index build error: {e}")
            return False

    # -----------------------------------------------------
    # Load Existing Index
    # -----------------------------------------------------
    def _load_index(self):
        try:
            idx_path = f"{self.index_path}.index"

            if os.path.exists(idx_path) and os.path.exists(self.meta_path):
                self.index = faiss.read_index(idx_path)

                with open(self.meta_path, "rb") as f:
                    self.metadata = pickle.load(f)

                logger.info(f"Loaded FAISS index: {len(self.metadata)} chunks")
            else:
                logger.warning("FAISS index not found - run /admin/rebuild-index")

        except Exception as e:
            logger.error(f"Index load error: {e}")

    # -----------------------------------------------------
    # Retrieval
    # -----------------------------------------------------
    async def retrieve_async(self, query: str, k: int) -> List[Dict]:
        if not self.index or not self.metadata:
            return []

        q = (query or "").strip()
        if not q:
            return []

        cached_vec = self._query_cache.get(q)

        if cached_vec is None:
            resp = await async_client.embeddings.create(
                input=[q],
                model=settings.embedding_model,
            )

            vec = np.array([resp.data[0].embedding], dtype=np.float32)
            faiss.normalize_L2(vec)
            self._query_cache.set(q, vec)
        else:
            vec = cached_vec

        def _search():
            scores, idxs = self.index.search(vec, k)
            results = []

            for score, idx in zip(scores[0], idxs[0]):
                if 0 <= idx < len(self.metadata):
                    if score < settings.min_retrieval_score:
                        continue  # filter weak matches

                    m = self.metadata[idx]
                    results.append({
                        "page": m["page"],
                        "content": m["content"],
                        "score": float(score),
                    })

            return results

        try:
            return await asyncio.to_thread(_search)
        except Exception as e:
            logger.error(f"Retrieve error: {e}")
            return []


rag_processor = RAGProcessor()