import re
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = ["python", "javascript", "typescript", "react", "html", "css", "sql",
          "git", "github", "streamlit", "scikit-learn", "nlp", "pandas", "numpy"]

def read_file(file):
    if file.name.lower().endswith(".pdf"):
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    if file.name.lower().endswith(".docx"):
        return "\n".join(p.text for p in Document(file).paragraphs)
    return file.read().decode("utf-8", errors="ignore")

def has(skill, text):
    return re.search(rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])", text.lower())

st.title("Mini ATS Resume Checker")
file = st.file_uploader("Upload resume", type=["pdf", "docx", "txt"])
jd = st.text_area("Paste job description")

if st.button("Analyze") and file and jd.strip():
    resume = read_file(file)
    wanted = [s for s in SKILLS if has(s, jd)]
    matched = [s for s in wanted if has(s, resume)]
    keyword_score = 100 * len(matched) / max(len(wanted), 1)
    vectors = TfidfVectorizer(stop_words="english").fit_transform([resume, jd])
    similarity_score = 100 * cosine_similarity(vectors[0], vectors[1])[0][0]
    st.metric("Score", f"{0.7 * keyword_score + 0.3 * similarity_score:.0f}/100")
    st.write("Matched:", ", ".join(matched) or "None")
    st.write("Missing:", ", ".join(s for s in wanted if s not in matched) or "None")
