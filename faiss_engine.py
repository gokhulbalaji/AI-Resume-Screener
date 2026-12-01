import faiss
import numpy as np
import pickle
import os

FAISS_INDEX_PATH = "faiss_index.bin"
FAISS_META_PATH  = "faiss_meta.pkl"
DIMENSION        = 384

# Global index and metadata
index    = None
metadata = []

def init_faiss():
    """Initialize or load existing FAISS index"""
    global index, metadata
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_META_PATH):
        index = faiss.read_index(FAISS_INDEX_PATH)
        with open(FAISS_META_PATH, 'rb') as f:
            metadata = pickle.load(f)
        print(f"FAISS loaded: {index.ntotal} resumes in index")
    else:
        index    = faiss.IndexFlatIP(DIMENSION)
        metadata = []
        print("FAISS initialized: empty index")

def add_resume_to_faiss(candidate_id, name, email, embedding, domain):
    """Add a resume embedding to FAISS index"""
    global index, metadata
    if index is None:
        init_faiss()
    vec = np.array([embedding], dtype=np.float32)
    faiss.normalize_L2(vec)
    index.add(vec)
    metadata.append({
        "id":     candidate_id,
        "name":   name,
        "email":  email,
        "domain": domain,
        "faiss_idx": index.ntotal - 1
    })
    save_faiss()

def search_similar_resumes(jd_embedding, top_k=10):
    """Search FAISS for most similar resumes to job description"""
    global index, metadata
    if index is None:
        init_faiss()
    if index.ntotal == 0:
        return []
    query = np.array([jd_embedding], dtype=np.float32)
    faiss.normalize_L2(query)
    k = min(top_k, index.ntotal)
    scores, indices = index.search(query, k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(metadata):
            result = metadata[idx].copy()
            result["similarity_score"] = round(float(scores[0][i]) * 100, 2)
            results.append(result)
    return results

def save_faiss():
    """Save FAISS index and metadata to disk"""
    global index, metadata
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(FAISS_META_PATH, 'wb') as f:
        pickle.dump(metadata, f)

def get_faiss_count():
    """Get total resumes in FAISS index"""
    global index
    if index is None:
        init_faiss()
    return index.ntotal if index else 0

def clear_faiss():
    """Clear all vectors from FAISS"""
    global index, metadata
    index    = faiss.IndexFlatIP(DIMENSION)
    metadata = []
    save_faiss()

# Initialize on import
init_faiss()