from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load BERT model once
print("Loading BERT embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("BERT model loaded!")

def get_embedding(text):
    """Convert text to 384-dimensional BERT vector"""
    try:
        embedding = model.encode([text])
        return embedding[0]
    except Exception as e:
        print(f"Embedding error: {e}")
        return np.zeros(384)

def get_semantic_score(resume_text, job_description):
    """Compute BERT semantic similarity between resume and JD"""
    try:
        resume_emb = model.encode([resume_text])
        jd_emb     = model.encode([job_description])
        score = cosine_similarity(resume_emb, jd_emb)[0][0]
        return round(float(score) * 100, 2)
    except:
        return 0.0

def get_batch_embeddings(texts):
    """Get embeddings for multiple texts at once"""
    try:
        return model.encode(texts)
    except:
        return [np.zeros(384) for _ in texts]