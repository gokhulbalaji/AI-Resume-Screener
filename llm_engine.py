from google import genai

# ── PUT YOUR GEMINI API KEY HERE ──
GEMINI_API_KEY = "your_actual_api_key"

client = genai.Client(api_key=GEMINI_API_KEY)

def ask_gemini(prompt):
    """Send prompt to Gemini and get response"""
    try:
        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )
        return response.text.strip()
    except Exception as e:
        return f"AI unavailable: {str(e)}"

def generate_match_explanation(context, score, matched_skills):
    prompt = f"""
You are an expert HR AI. Analyze this candidate.

{context}

MATCH SCORE: {score}%
MATCHED SKILLS: {', '.join(matched_skills)}

Write a professional 3-sentence analysis:
1. Overall match quality
2. Strongest relevant skills
3. Key areas to probe in interview

Keep it under 80 words. Be specific.
"""
    return ask_gemini(prompt)

def generate_interview_questions(context, skill_gaps):
    prompt = f"""
You are a senior technical recruiter.

{context}

SKILL GAPS: {', '.join(skill_gaps) if skill_gaps else 'None'}

Generate exactly 5 interview questions:
- 2 questions on strongest matched skills
- 2 questions on work experience or projects
- 1 question on skill gaps or learning ability

Format as numbered list. Be technical and specific.
"""
    return ask_gemini(prompt)

def generate_candidate_summary(context):
    prompt = f"""
You are an expert resume analyst.

{context}

Provide a structured summary:
- Professional Summary (2 sentences)
- Key Strengths (3 bullet points)
- Relevant Experience (2 bullet points)
- Education Highlight (1 line)

Be concise and relevant to the job requirements.
"""
    return ask_gemini(prompt)

def identify_skill_gaps(context, required_skills, candidate_skills):
    missing = [s for s in required_skills
               if s.lower() not in [c.lower() for c in candidate_skills]]
    prompt = f"""
You are a career development AI.

{context}

REQUIRED SKILLS: {', '.join(required_skills)}
CANDIDATE HAS: {', '.join(candidate_skills)}
MISSING SKILLS: {', '.join(missing)}

Provide:
1. TOP 3 CRITICAL MISSING SKILLS
2. LEARNING RECOMMENDATION for each
3. ESTIMATED TIME TO FILL EACH GAP

Be specific and actionable.
"""
    return ask_gemini(prompt), missing

def generate_xai_explanation(context, score, matched_skills,
                              skill_gaps, ranking_position):
    prompt = f"""
You are an Explainable AI system for HR recruitment.

{context}

FINAL SCORE: {score}%
RANK POSITION: #{ranking_position}
MATCHED SKILLS: {', '.join(matched_skills)}
SKILL GAPS: {', '.join(skill_gaps)}

Explain the AI decision clearly:
1. WHY this score?
2. WHY this ranking?
3. WHICH skills matched and HOW STRONGLY?
4. WHICH skills are missing and HOW CRITICAL?
5. RESUME EVIDENCE supporting the score

Use simple language HR can understand.
Format with clear headers.
"""
    return ask_gemini(prompt)

def rank_candidates_with_llm(candidates_summary, job_description):
    prompt = f"""
You are a senior HR AI consultant.

JOB REQUIREMENTS:
{job_description[:400]}

SHORTLISTED CANDIDATES:
{candidates_summary}

Provide:
1. TOP PICK recommendation and why (2 sentences)
2. One-line assessment for each candidate
3. Any RED FLAGS to watch for

Keep under 200 words. Be direct.
"""
    return ask_gemini(prompt)
