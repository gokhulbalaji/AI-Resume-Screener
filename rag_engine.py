from embedding_engine import get_embedding
from faiss_engine import search_similar_resumes

def build_rag_context(job_description, candidate_profile, raw_text):
    """
    RAG Pipeline:
    1. Retrieve relevant resume sections
    2. Combine with job requirements
    3. Build context for LLM
    """
    # Extract most relevant sections from resume
    lines = raw_text.split('\n')
    relevant_lines = []

    # Keywords from JD
    jd_words = set(job_description.lower().split())

    for line in lines:
        if not line.strip():
            continue
        line_words = set(line.lower().split())
        overlap = len(jd_words.intersection(line_words))
        if overlap >= 2:
            relevant_lines.append(line.strip())

    # Build evidence text
    evidence = '\n'.join(relevant_lines[:20])

    # Build full RAG context
    context = f"""
JOB REQUIREMENTS:
{job_description}

CANDIDATE PROFILE:
Name: {candidate_profile.get('name', 'N/A')}
Skills: {', '.join(candidate_profile.get('skills', []))}
Education: {', '.join(candidate_profile.get('education', []))}
Experience: {', '.join(candidate_profile.get('experience', []))}
Projects: {', '.join(candidate_profile.get('projects', []))}
Certifications: {', '.join(candidate_profile.get('certifications', []))}

RELEVANT RESUME EVIDENCE:
{evidence}
"""
    return context

def retrieve_top_candidates(job_description, top_k=10):
    """
    Full RAG retrieval:
    Get JD embedding → Search FAISS → Return top candidates
    """
    jd_embedding = get_embedding(job_description)
    results = search_similar_resumes(jd_embedding, top_k=top_k)
    return results