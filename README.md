# 🚀 AI Resume Screener – AI-Powered Recruitment Intelligent System

An AI-powered recruitment platform designed to automate resume screening and evaluate candidate suitability against job descriptions using NLP, Semantic Search, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs).

## 🌐 Live Demo

**[Click here to access the AI Resume Screener](https://ai-resume-screener-mysa5mv8bx56hinszknu5l.streamlit.app/)**

## 📌 Project Overview

The AI Resume Screener simplifies the recruitment process by extracting information from resumes, analyzing candidate skills, and matching profiles with job descriptions.

It uses NLP techniques, vector embeddings, FAISS similarity search, and Gemini-powered AI evaluation to assist recruiters in candidate assessment.

## ✨ Key Features

- 📄 PDF and DOCX Resume Parsing
- 🧠 NLP-Based Information Extraction
- 🎯 Resume and Job Description Matching
- 🔍 Semantic Similarity using Sentence Transformers
- ⚡ FAISS-Based Vector Search
- 🤖 RAG-Based Resume Evaluation
- 📊 Candidate Matching Scores and Explanations
- 💡 AI-Generated Interview Questions
- 🌐 Multilingual Resume Processing
- 👨‍💼 Candidate and HR Portals
- 📈 Candidate Ranking and Evaluation

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| NLP | spaCy |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Generative AI | Google Gemini API |
| Document Processing | PyMuPDF, python-docx |
| Database | SQLite |
| Data Processing | Pandas |

## 🏗️ System Workflow

1. Upload candidate resumes and job descriptions.
2. Extract resume text from PDF and DOCX documents.
3. Identify skills, education, experience, projects, and certifications.
4. Generate semantic embeddings using Sentence Transformers.
5. Retrieve relevant resume sections using FAISS.
6. Apply RAG-based processing and LLM evaluation.
7. Generate candidate matching scores and explanations.
8. Provide interview questions and candidate evaluation results.

## 📂 Project Structure

```text
AI-Resume-Screener/
│
├── app.py
├── multilingual.py
├── resume_parser.py
├── nlp_extractor.py
├── matcher.py
├── llm_engine.py
├── requirements.txt
└── README.md
```

*Note: Additional project files and folders may exist in the repository.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/gokhulbalaji/AI-Resume-Screener.git
cd AI-Resume-Screener
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API credentials

Configure the required Google Gemini API key using Streamlit Secrets.

Never upload API keys or passwords to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

🔗 **Live Application:**  
https://ai-resume-screener-mysa5mv8bx56hinszknu5l.streamlit.app/

## 🎯 Project Objective

To develop an intelligent recruitment assistance system that reduces manual resume screening effort and provides structured, AI-assisted candidate evaluation.

## 👨‍💻 Developer

**Gokhul Balaji G S**

B.E. Computer Science and Engineering  
Paavai Engineering College

🔗 GitHub: https://github.com/gokhulbalaji

---

⭐ If you find this project interesting, consider giving this repository a star!
