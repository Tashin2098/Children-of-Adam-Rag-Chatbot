#!/usr/bin/env python3
import sys

sys.path.insert(0, "app")

from services.rag import rag_processor
from config import settings

if __name__ == "__main__":
    print("🔨 Building FAISS index...")
    print(f"PDF: {settings.pdf_path}")
    print(f"Chunk size: {settings.chunk_size}")
    print(f"Chunk overlap: {settings.chunk_overlap}")
    print(f"Embedding model: {settings.embedding_model}")

    ok = rag_processor.build_index(settings.pdf_path)

    if ok:
        print("✅ INDEX BUILD SUCCESS!")
        print(f"📊 Total chunks: {len(rag_processor.metadata)}")
        print("💾 Saved to: app/rag/faiss_index/")
    else:
        print("❌ INDEX BUILD FAILED!")
        sys.exit(1)