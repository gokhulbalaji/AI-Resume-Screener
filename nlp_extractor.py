import re
import spacy

try:
    nlp = spacy.load("en_core_web_sm")
except:
    nlp = None

SKILLS_LIST = [
    "Python","Java","Javascript","C++","C#","SQL","HTML","CSS","React","Nodejs",
    "Django","Flask","Fastapi","Machine Learning","Deep Learning","Data Science",
    "Tensorflow","Pytorch","Keras","Pandas","Numpy","Scikit-Learn","Mongodb",
    "Postgresql","Mysql","Docker","Kubernetes","Aws","Azure","Git","Linux","Excel",
    "Communication","Teamwork","Leadership","Problem Solving","R","Tableau",
    "Power BI","Spark","Hadoop","Scala","Swift","Kotlin","Ruby","Php"
]

def extract_name(text):
    try:
        if nlp:
            doc = nlp(text[:1000])
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    name = ent.text.strip()
                    if 2 <= len(name.split()) <= 4:
                        return name
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        for line in lines[:5]:
            words = line.split()
            if (2 <= len(words) <= 4 and
                all(w[0].isupper() for w in words if w) and
                not any(char.isdigit() for char in line) and
                "@" not in line and len(line) < 50):
                return line.strip()
        return "Candidate"
    except:
        return "Candidate"

def extract_email(text):
    try:
        match = re.findall(r'[a-zA-Z0-9+_.-]+@[a-zA-Z0-9.-]+', text)
        return match[0] if match else "N/A"
    except:
        return "N/A"

def extract_phone(text):
    try:
        match = re.findall(r'(\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}', text)
        return match[0] if match else "N/A"
    except:
        return "N/A"

def extract_skills(text):
    try:
        text_lower = text.lower()
        found = []
        for skill in SKILLS_LIST:
            if skill.lower() in text_lower:
                found.append(skill)
        return found
    except:
        return []

def extract_education(text):
    try:
        keywords = ["b.tech","m.tech","bsc","msc","mba","phd","bachelor",
                    "master","degree","university","college","institute",
                    "b.e","m.e","diploma","10th","12th","sslc","hsc"]
        lines = text.split("\n")
        edu = []
        for line in lines:
            if any(kw in line.lower() for kw in keywords):
                line = line.strip()
                if line and len(line) > 5:
                    edu.append(line)
        return edu[:4] if edu else ["Not detected"]
    except:
        return ["Not detected"]

def extract_experience(text):
    try:
        keywords = ["experience","worked","developer","engineer","analyst",
                    "manager","intern","internship","years","months",
                    "role","position","company","organization"]
        lines = text.split("\n")
        exp = []
        for line in lines:
            if any(kw in line.lower() for kw in keywords):
                line = line.strip()
                if line and len(line) > 10:
                    exp.append(line)
        return exp[:4] if exp else ["Not detected"]
    except:
        return ["Not detected"]

def extract_projects(text):
    try:
        keywords = ["project","built","developed","created","implemented",
                    "designed","system","application","app","website",
                    "tool","platform","developed","created"]
        lines = text.split("\n")
        projects = []
        for line in lines:
            if any(kw in line.lower() for kw in keywords):
                line = line.strip()
                if line and len(line) > 10:
                    projects.append(line)
        return projects[:4] if projects else ["Not detected"]
    except:
        return ["Not detected"]

def extract_certifications(text):
    try:
        keywords = ["certification","certified","certificate","aws",
                    "google","microsoft","coursera","udemy","completion",
                    "credential","license","accredited"]
        lines = text.split("\n")
        certs = []
        for line in lines:
            if any(kw in line.lower() for kw in keywords):
                line = line.strip()
                if line and len(line) > 5:
                    certs.append(line)
        return certs[:4] if certs else ["Not detected"]
    except:
        return ["Not detected"]

def extract_info(text):
    """Main function — extracts all info from resume text"""
    return {
        "name":           extract_name(text),
        "email":          extract_email(text),
        "phone":          extract_phone(text),
        "skills":         extract_skills(text),
        "education":      extract_education(text),
        "experience":     extract_experience(text),
        "projects":       extract_projects(text),
        "certifications": extract_certifications(text),
    }