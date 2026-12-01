import json
import csv
import os
from datetime import datetime

ATS_EXPORT_DIR = "ats_exports"

def export_to_ats_json(candidates, job_domain, job_description):
    """Export results in ATS-compatible JSON format"""
    os.makedirs(ATS_EXPORT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    ats_data = {
        "export_timestamp":   timestamp,
        "job_domain":         job_domain,
        "job_description":    job_description[:500],
        "total_candidates":   len(candidates),
        "screening_engine":   "HireAI v2.0 — LLM + RAG",
        "candidates": []
    }

    for i, c in enumerate(candidates):
        ats_data["candidates"].append({
            "rank":            i + 1,
            "name":            c.get("Name", "N/A"),
            "email":           c.get("Email", "N/A"),
            "phone":           c.get("Phone", "N/A"),
            "ai_score":        c.get("Score", 0),
            "skill_match_pct": c.get("Skill Match %", 0),
            "matched_skills":  c.get("Matched Skills", "").split(", "),
            "education":       c.get("Education", "N/A"),
            "status":          "SHORTLISTED" if c.get("Score", 0) >= 50 else "REJECTED",
            "applied_on":      c.get("Applied On", "N/A"),
            "screening_method":"HireAI LLM+RAG Pipeline",
        })

    filepath = os.path.join(ATS_EXPORT_DIR, f"ats_export_{timestamp}.json")
    with open(filepath, 'w') as f:
        json.dump(ats_data, f, indent=2)
    return filepath

def export_to_ats_csv(candidates, job_domain):
    """Export results in ATS-compatible CSV format"""
    os.makedirs(ATS_EXPORT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath  = os.path.join(ATS_EXPORT_DIR, f"ats_export_{timestamp}.csv")

    fieldnames = ["Rank","Name","Email","Phone","AI Score",
                  "Skill Match %","Matched Skills","Education",
                  "Status","Applied On","Job Domain"]

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, c in enumerate(candidates):
            writer.writerow({
                "Rank":           i + 1,
                "Name":           c.get("Name", "N/A"),
                "Email":          c.get("Email", "N/A"),
                "Phone":          c.get("Phone", "N/A"),
                "AI Score":       c.get("Score", 0),
                "Skill Match %":  c.get("Skill Match %", 0),
                "Matched Skills": c.get("Matched Skills", ""),
                "Education":      c.get("Education", "N/A"),
                "Status":         "SHORTLISTED" if c.get("Score",0) >= 50 else "REJECTED",
                "Applied On":     c.get("Applied On", "N/A"),
                "Job Domain":     job_domain,
            })
    return filepath

def generate_ats_summary(candidates, job_domain):
    """Generate ATS summary report"""
    total       = len(candidates)
    shortlisted = len([c for c in candidates if c.get("Score", 0) >= 50])
    avg_score   = sum(c.get("Score", 0) for c in candidates) / total if total > 0 else 0
    top_score   = max((c.get("Score", 0) for c in candidates), default=0)

    return {
        "Job Domain":        job_domain,
        "Total Screened":    total,
        "Shortlisted":       shortlisted,
        "Rejected":          total - shortlisted,
        "Average AI Score":  f"{avg_score:.1f}%",
        "Top Score":         f"{top_score}%",
        "Screening Engine":  "HireAI v2.0",
        "Pipeline":          "Multilingual → NLP → BERT → FAISS → RAG → LLM → XAI",
        "Export Time":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }