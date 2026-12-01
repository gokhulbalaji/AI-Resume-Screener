from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def match_resume_to_job(resume_text, job_desc):
    if not resume_text or not job_desc:
        return 0.0

    documents = [resume_text, job_desc]

    tfidf = TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2)   # captures phrases like "machine learning"
    )
    vectors = tfidf.fit_transform(documents)
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

    return round(score * 100, 2)

def get_matched_keywords(resume_text, job_desc):
    if not resume_text or not job_desc:
        return []

    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    tfidf.fit_transform([resume_text, job_desc])

    resume_words = set(resume_text.lower().split())
    job_words    = set(job_desc.lower().split())

    matched = resume_words.intersection(job_words)
    # filter out short/common words
    matched = [w for w in matched if len(w) > 3]
    return sorted(matched)
def combined_score(tfidf_score, bert_score, skill_pct):
    """
    Hybrid scoring:
    - TF-IDF keyword match (20%)
    - BERT semantic similarity (50%)
    - Skill match percentage (30%)
    """
    final = (tfidf_score * 0.20) + (bert_score * 0.50) + (skill_pct * 0.30)
    return round(final, 2)