#!/usr/bin/env python3
"""
View all chunks stored in FAISS metadata
"""
import sys
import os
sys.path.insert(0, 'app')

import pickle
from app.config import settings

meta_path = f"{settings.faiss_index_path}.meta.pkl"
print(f"📂 Loading metadata from: {meta_path}")

if not os.path.exists(meta_path):
    print("❌ No metadata found! Run `python build_index.py` first")
    exit(1)

# Load metadata
with open(meta_path, "rb") as f:
    metadata = pickle.load(f)

print(f"\n📊 STATS")
print(f"Total chunks: {len(metadata)}")
print(f"Avg chunk length: {sum(len(m['content']) for m in metadata) // len(metadata)} chars")
print("\n" + "="*80)
print("ALL CHUNKS:")
print("="*80)

for i, chunk in enumerate(metadata):
    print(f"\n📄 CHUNK #{i+1} (Page {chunk['page']}, idx {chunk['chunk_idx']})")
    print(f"Length: {len(chunk['content'])} chars")
    print("-" * 40)
    print(chunk['content'])
    print("-" * 40)

print(f"\n✅ Done! {len(metadata)} chunks loaded.")
