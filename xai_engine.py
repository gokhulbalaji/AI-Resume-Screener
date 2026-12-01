def generate_xai_report(candidate_name, score, matched_skills,
                         skill_gaps, jd_keywords, resume_evidence):
    """
    Explainable AI Report — explains WHY the AI made this decision
    """
    total_required = len(matched_skills) + len(skill_gaps)
    skill_coverage = round((len(matched_skills) / total_required) * 100, 1) if total_required > 0 else 0

    report = {
        "candidate_name":    candidate_name,
        "final_score":       score,
        "decision":          "SHORTLISTED" if score >= 50 else "NOT SHORTLISTED",
        "score_breakdown": {
            "skills_matched":    len(matched_skills),
            "skills_missing":    len(skill_gaps),
            "skill_coverage_%":  skill_coverage,
        },
        "matched_skills":    matched_skills,
        "missing_skills":    skill_gaps,
        "resume_evidence":   resume_evidence[:5],
        "why_this_score":    _explain_score(score, matched_skills, skill_gaps),
        "why_this_ranking":  _explain_ranking(score),
        "recommendation":    _get_recommendation(score),
    }
    return report

def _explain_score(score, matched, gaps):
    reasons = []
    if len(matched) > 5:
        reasons.append(f"Strong skill coverage — {len(matched)} required skills found")
    elif len(matched) > 2:
        reasons.append(f"Moderate skill match — {len(matched)} required skills found")
    else:
        reasons.append(f"Low skill match — only {len(matched)} required skills found")

    if len(gaps) > 5:
        reasons.append(f"Significant gaps — {len(gaps)} required skills missing")
    elif len(gaps) > 0:
        reasons.append(f"Minor gaps — {len(gaps)} skills to develop")
    else:
        reasons.append("No skill gaps detected")

    if score >= 75:
        reasons.append("BERT semantic analysis shows strong conceptual alignment with job requirements")
    elif score >= 50:
        reasons.append("BERT semantic analysis shows moderate alignment with job requirements")
    else:
        reasons.append("BERT semantic analysis shows weak alignment with job requirements")

    return '. '.join(reasons)

def _explain_ranking(score):
    if score >= 85:
        return "Ranked at top — excellent match across all evaluation criteria"
    elif score >= 70:
        return "Ranked high — strong match with minor skill gaps"
    elif score >= 55:
        return "Ranked mid — meets core requirements but has notable gaps"
    elif score >= 40:
        return "Ranked low — partial match, significant development needed"
    else:
        return "Not ranked — insufficient match with job requirements"

def _get_recommendation(score):
    if score >= 75:
        return "STRONGLY RECOMMEND — Fast-track to technical interview"
    elif score >= 60:
        return "RECOMMEND — Schedule phone screening"
    elif score >= 45:
        return "CONSIDER — Manual review of full resume advised"
    else:
        return "DO NOT SHORTLIST — Does not meet minimum requirements"

def format_xai_for_display(xai_report):
    """Format XAI report for Streamlit display"""
    return {
        "Score":          f"{xai_report['final_score']}%",
        "Decision":       xai_report['decision'],
        "Recommendation": xai_report['recommendation'],
        "Why This Score": xai_report['why_this_score'],
        "Why This Rank":  xai_report['why_this_ranking'],
        "Skills Matched": ', '.join(xai_report['matched_skills']),
        "Skills Missing": ', '.join(xai_report['missing_skills']),
        "Coverage":       f"{xai_report['score_breakdown']['skill_coverage_%']}%",
    }