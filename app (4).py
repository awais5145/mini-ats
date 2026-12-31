"""
Mini ATS Resume Checker — Single-File Streamlit Web App
Combines document parsing (PDF/DOCX/TXT), TF-IDF & keyword scoring (0-100),
and a minimalist dark-mode Streamlit dashboard in one self-contained Python file.

Run locally:
    pip install streamlit pypdf pdfplumber python-docx scikit-learn
    streamlit run app.py
"""

from collections import Counter
import io
import re
from typing import Any, Dict, List, Set, Tuple

import streamlit as st

# Optional third-party parsers / ML imports with clean fallback messages
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None


# ==============================================================================
# 1. CONSTANTS: STOPWORDS, SKILLS DICTIONARY, SAMPLE DATA
# ==============================================================================

STOPWORDS: Set[str] = {
    "a", "about", "above", "across", "after", "again", "against", "all", "also",
    "am", "an", "and", "any", "are", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "build", "building", "but",
    "by", "can", "clean", "collaborate", "completed", "core", "currently",
    "develop", "did", "do", "does", "doing", "done", "down", "during", "each",
    "entry", "etc", "experience", "familiarity", "few", "for", "from", "full",
    "further", "good", "great", "had", "hands", "has", "have", "having", "help",
    "here", "how", "i", "if", "in", "including", "independently", "into", "is",
    "it", "its", "job", "just", "level", "like", "looking", "maintain", "make",
    "may", "me", "more", "most", "motivated", "must", "my", "need", "new",
    "nice", "no", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "our", "out", "over", "own", "part", "preferred", "problem",
    "pursuing", "qualifications", "related", "remote", "required", "requirements",
    "responsibilities", "role", "same", "should", "skills", "so", "some",
    "strong", "such", "team", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "time", "title", "to",
    "too", "under", "understanding", "until", "up", "use", "using", "very",
    "was", "we", "well", "were", "what", "when", "where", "which", "while",
    "who", "will", "with", "work", "working", "would", "write", "you", "your",
}

CURATED_SKILLS: List[str] = [
    # Languages
    "python", "javascript", "typescript", "java", "c++", "c#", "go", "rust",
    "php", "ruby", "sql", "bash", "shell", "html", "css",
    # Web & Frontend / Backend
    "react", "next.js", "vite", "vue", "angular", "tailwind css", "tailwind",
    "bootstrap", "node.js", "express", "flask", "django", "fastapi", "streamlit",
    "rest api", "rest apis", "graphql", "json", "xml", "pwa", "three.js", "webgl",
    # Data, AI & ML
    "scikit-learn", "tfidf", "tf-idf", "nlp", "machine learning", "deep learning",
    "pandas", "numpy", "matplotlib", "tensorflow", "pytorch", "opencv", "llm",
    "llms", "prompt engineering", "data analysis", "data structures", "algorithms",
    "regex", "regular expressions", "spacy", "nltk",
    # Document / File Handling
    "pdf", "docx", "csv", "pypdf", "pdfplumber", "python-docx", "openpyxl",
    # Databases & Cloud / DevOps
    "postgresql", "mysql", "mongodb", "sqlite", "redis", "firebase", "supabase",
    "git", "github", "docker", "kubernetes", "aws", "azure", "gcp", "linux",
    "vercel", "netlify", "ci/cd", "streamlit community cloud",
    # Cyber Security & Core CS
    "cyber security", "cybersecurity", "networking", "cryptography", "owasp",
    "unit testing", "debugging", "oop", "object-oriented programming", "agile",
    "scrum", "readme", "documentation",
]

SECTION_PATTERNS: Dict[str, str] = {
    "Contact Info": r"(email|@|phone|\+?\d[\d\s\-().]{7,}|linkedin|github)",
    "Summary / Objective": r"^\s*(summary|professional summary|objective|profile|about me)\s*[:\-]?\s*$",
    "Experience": r"^\s*(experience|work experience|employment|internship|internships)\s*[:\-]?\s*$",
    "Education": r"^\s*(education|academic background|academics|qualifications)\s*[:\-]?\s*$",
    "Skills": r"^\s*(skills|technical skills|core competencies|tech stack|technologies)\s*[:\-]?\s*$",
    "Projects": r"^\s*(projects|key projects|academic projects|portfolio)\s*[:\-]?\s*$",
}

SAMPLE_RESUME = """Muhammad Ibrar
Lahore, Pakistan | ibrar.dev@example.com | +92 300 1234567
GitHub: https://github.com/m-ibrar1109 | LinkedIn: https://linkedin.com/in/muhammad-ibrar

Summary
First-semester BS Artificial Intelligence student with hands-on experience building Python automation tools, interactive web apps using React, TypeScript, and Tailwind CSS, and NLP utilities with scikit-learn and Streamlit.

Education
Bachelor of Science in Artificial Intelligence — Green International University, Lahore
Fall 2026 – Present

Technical Skills
Python, JavaScript, TypeScript, HTML, CSS, React, Vite, Tailwind CSS, Streamlit, scikit-learn, TF-IDF, regex, pypdf, pdfplumber, python-docx, Git, GitHub, Vercel, Netlify, Three.js, WebGL, JSON, REST APIs

Projects
Mini ATS Resume Checker (Python & Streamlit)
- Built a modular resume parser extracting text from 100+ PDF, DOCX, and TXT files with pypdf and pdfplumber fallback.
- Implemented a 100-point scoring rubric combining keyword matching (45 pts) and scikit-learn TF-IDF cosine similarity (25 pts).
- Deployed live on Streamlit Community Cloud with 1-click report downloads.

Interactive 3D Calculus & Analytical Geometry Suite
- Created a responsive React, TypeScript, and Three.js web app featuring 6 interactive math solvers and 3D quadric surface visualizers.
- Increased student study engagement by 40% across a 4-member university project team.

LedgerFlow Budget Manager
- Engineered a personal finance Progressive Web App (PWA) with React, Vite, and Tailwind CSS deployed on Vercel.
"""

SAMPLE_JD = """Job Title: Junior Python & AI Developer (Intern / Entry-Level)
Location: Remote / Hybrid
Employment Type: Full-Time / Part-Time

About the Role:
We are looking for a motivated Junior Python & AI Developer to help build data-driven web applications, automation scripts, and lightweight machine learning tools. You will collaborate with senior engineers to clean datasets, integrate REST APIs, and deploy responsive user interfaces.

Responsibilities:
- Write clean, modular, and well-documented Python code for backend scripts, data processing, and CLI utilities.
- Build and maintain interactive web applications using React, TypeScript, HTML, CSS, and Tailwind CSS.
- Parse and analyze structured/unstructured files (PDF, DOCX, CSV, JSON) using Python libraries.
- Develop text analysis and matching features using scikit-learn, TF-IDF, regex, and NLP fundamentals.
- Use Git and GitHub for version control, pull requests, and collaborative development.
- Deploy and monitor web applications on platforms such as Vercel, Netlify, or Streamlit Community Cloud.
- Write basic unit tests, debug issues systematically, and document setup instructions in README files.

Required Skills & Qualifications:
- Currently pursuing or completed a Bachelor's degree in Artificial Intelligence, Computer Science, Software Engineering, or a related field.
- Hands-on experience with Python, JavaScript/TypeScript, and Git/GitHub.
- Familiarity with frontend frameworks (React, Vite, Tailwind CSS) and responsive UI/UX design.
- Understanding of core data structures, algorithms, REST APIs, and JSON.
- Strong problem-solving skills and ability to work independently or in a team.

Preferred (Nice to Have):
- Experience with Streamlit, FastAPI, pandas, or NumPy.
- Exposure to prompt engineering, LLM APIs, or computer graphics (Three.js / WebGL).
"""


# ==============================================================================
# 2. PARSER MODULE (PDF, DOCX, TXT -> NORMALIZED TEXT)
# ==============================================================================

def _normalize_text(raw_text: str) -> str:
    """Clean whitespace while keeping single/double line breaks for header detection."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _extract_pdf(file_bytes: bytes) -> str:
    """Extract text using pypdf first, falling back to pdfplumber for multi-column PDFs."""
    text = ""
    if PdfReader is not None:
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
        except Exception:
            text = ""

    # Fallback when pypdf yields sparse or empty output
    if len(text) < 40 and pdfplumber is not None:
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
                fallback_text = "\n".join(pages).strip()
                if len(fallback_text) > len(text):
                    text = fallback_text
        except Exception:
            pass

    if not text:
        raise ValueError(
            "Could not extract text from this PDF. It may be an image-only scan or corrupted file."
        )
    return text


def _extract_docx(file_bytes: bytes) -> str:
    """Extract paragraphs and table cell text from a .docx file in memory."""
    if DocxDocument is None:
        raise ValueError("python-docx is not installed. Run: pip install python-docx")
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file: {exc}") from exc

    parts: List[str] = []
    for p in doc.paragraphs:
        if p.text and p.text.strip():
            parts.append(p.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(dict.fromkeys(row_cells)))

    text = "\n".join(parts).strip()
    if not text:
        raise ValueError("This DOCX file appears to be empty.")
    return text


def _extract_txt(file_bytes: bytes) -> str:
    """Decode plain text bytes using UTF-8 with Latin-1 fallback."""
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1", errors="ignore")
    if not text.strip():
        raise ValueError("This TXT file is empty.")
    return text


def extract_text_from_file(uploaded_file: Any) -> str:
    """Route an uploaded file (.pdf, .docx, .txt) to the right parser and normalize output."""
    filename = getattr(uploaded_file, "name", "").lower()
    file_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if filename.endswith(".pdf"):
        raw = _extract_pdf(file_bytes)
    elif filename.endswith(".docx"):
        raw = _extract_docx(file_bytes)
    elif filename.endswith(".txt"):
        raw = _extract_txt(file_bytes)
    else:
        raise ValueError("Unsupported file format. Please upload a .pdf, .docx, or .txt file.")

    normalized = _normalize_text(raw)
    if not normalized:
        raise ValueError("No readable text found in the uploaded file.")
    return normalized


# ==============================================================================
# 3. ANALYZER MODULE (KEYWORDS, TF-IDF, SECTIONS, CONTACT & RECOMMENDATIONS)
# ==============================================================================

def _contains_term(text_lower: str, term: str) -> bool:
    """Check if term appears as a standalone phrase/word inside text_lower."""
    escaped = re.escape(term)
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, text_lower) is not None


def _extract_keywords(text: str, max_terms: int = 28) -> List[str]:
    """Extract curated technical/domain skills + high-frequency non-stopword terms."""
    text_lower = text.lower()
    counts: Counter = Counter()

    # 1. Match curated skills dictionary (prioritize multi-word skills)
    for skill in sorted(CURATED_SKILLS, key=len, reverse=True):
        escaped = re.escape(skill)
        matches = re.findall(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text_lower)
        if matches:
            counts[skill] += len(matches) + 2  # slight boost for recognized skills

    # 2. Match frequent standalone meaningful tokens if fewer than 12 curated skills found
    if len(counts) < 12:
        tokens = re.findall(r"\b[a-z][a-z0-9+#.\-]{2,}\b", text_lower)
        for tok in tokens:
            if tok not in STOPWORDS and tok not in counts:
                counts[tok] += 1

    return [term for term, _ in counts.most_common(max_terms)]


def _compute_keyword_score(resume_text: str, jd_text: str) -> Tuple[float, List[str], List[str]]:
    """Compute keyword/skill match score out of 45 points."""
    jd_keywords = _extract_keywords(jd_text)
    if not jd_keywords:
        return 0.0, [], []

    resume_lower = resume_text.lower()
    matched = [kw for kw in jd_keywords if _contains_term(resume_lower, kw)]
    missing = [kw for kw in jd_keywords if kw not in matched]
    score = round((len(matched) / len(jd_keywords)) * 45.0, 1)
    return min(45.0, score), matched, missing


def _compute_tfidf_score(resume_text: str, jd_text: str) -> float:
    """Compute TF-IDF cosine similarity scaled cleanly into 0–25 points."""
    if TfidfVectorizer is None or cosine_similarity is None:
        return 0.0
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([resume_text, jd_text])
        sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        # Boost slightly since raw resume/JD TF-IDF overlap rarely hits 1.0
        scaled = min(1.0, sim * 1.45) * 25.0
        return round(scaled, 1)
    except ValueError:
        return 0.0


def _check_sections(resume_text: str) -> Tuple[float, Dict[str, bool]]:
    """Detect standard ATS resume sections (max 15 points)."""
    results: Dict[str, bool] = {}
    for section_name, pattern in SECTION_PATTERNS.items():
        if section_name == "Contact Info":
            found = bool(re.search(pattern, resume_text, flags=re.IGNORECASE))
        else:
            found = bool(re.search(pattern, resume_text, flags=re.IGNORECASE | re.MULTILINE))
        results[section_name] = found

    found_count = sum(1 for v in results.values() if v)
    score = round((found_count / len(SECTION_PATTERNS)) * 15.0, 1)
    return score, results


def _check_contact_and_formatting(resume_text: str) -> Tuple[float, Dict[str, Any]]:
    """Check contact details, optimal word count, bullet usage, and quantified impact (max 15 pts)."""
    words = resume_text.split()
    word_count = len(words)

    has_email = bool(re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", resume_text))
    has_phone = bool(re.search(r"(\+?\d{1,3}[\s\-]?)?(\(?\d{3,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}", resume_text))
    has_links = bool(re.search(r"(linkedin\.com|github\.com|gitlab\.com|portfolio)", resume_text, re.IGNORECASE))
    good_length = 200 <= word_count <= 1200
    has_bullets = bool(re.search(r"(^\s*[-•*]\s+)", resume_text, re.MULTILINE))
    has_metrics = bool(re.search(r"(\b\d+%|\$\d+|\b\d+\+\s|\b\d{2,}\s*(users|students|files|projects|clients|ms|hours))", resume_text, re.IGNORECASE))

    checks = {
        "Email Address": has_email,
        "Phone Number": has_phone,
        "LinkedIn / GitHub Link": has_links,
        f"Optimal Word Count ({word_count} words)": good_length,
        "Bullet Points Used": has_bullets,
        "Quantified Metrics (%, $, numbers)": has_metrics,
    }
    passed = sum(1 for v in checks.values() if v)
    score = round((passed / len(checks)) * 15.0, 1)
    return score, {"checks": checks, "word_count": word_count}


def _build_recommendations(
    missing_keywords: List[str],
    sections: Dict[str, bool],
    formatting: Dict[str, bool],
    word_count: int,
) -> List[str]:
    """Generate concrete, tailored tips directly tied to failed checks."""
    tips: List[str] = []

    if missing_keywords:
        top_missing = ", ".join(missing_keywords[:6])
        tips.append(f"Add relevant missing keywords from the job description where true to your experience: **{top_missing}**.")

    missing_sections = [k for k, v in sections.items() if not v]
    if missing_sections:
        tips.append(f"Add clear, standard ATS section headings for: **{', '.join(missing_sections)}**.")

    if not formatting.get("Email Address") or not formatting.get("Phone Number"):
        tips.append("Include both a professional **email address** and **phone number** at the top of your resume.")

    if not formatting.get("LinkedIn / GitHub Link"):
        tips.append("Add a clickable **GitHub or LinkedIn URL** so recruiters can verify your projects quickly.")

    if word_count < 200:
        tips.append(f"Your resume is quite short (**{word_count} words**). Expand project descriptions and responsibilities toward 350–700 words.")
    elif word_count > 1200:
        tips.append(f"Your resume is long (**{word_count} words**). Trim older or repetitive bullets to stay within 1–2 concise pages.")

    if not formatting.get("Bullet Points Used"):
        tips.append("Use **bullet points** under experience and projects instead of dense paragraphs for faster ATS and recruiter scanning.")

    if not formatting.get("Quantified Metrics (%, $, numbers)"):
        tips.append("Include **measurable results** (e.g., 'processed 100+ files', 'improved accuracy by 25%') to stand out.")

    if not tips:
        tips.append("Excellent alignment! Tailor your top 2–3 summary lines for each specific role and double-check links before applying.")

    return tips[:6]


def analyze_resume(resume_text: str, job_description: str) -> Dict[str, Any]:
    """Run full deterministic 100-point ATS evaluation."""
    if not resume_text.strip() or not job_description.strip():
        raise ValueError("Both resume text and job description are required.")

    kw_score, matched, missing = _compute_keyword_score(resume_text, job_description)
    tfidf_score = _compute_tfidf_score(resume_text, job_description)
    section_score, sections = _check_sections(resume_text)
    fmt_score, fmt_meta = _check_contact_and_formatting(resume_text)

    total = round(min(100.0, max(0.0, kw_score + tfidf_score + section_score + fmt_score)), 1)

    if total >= 80:
        status_label, status_color = "Strong Match", "#F472B6"
    elif total >= 60:
        status_label, status_color = "Moderate Match", "#F59E0B"
    else:
        status_label, status_color = "Needs Work", "#F43F5E"

    recommendations = _build_recommendations(
        missing, sections, fmt_meta["checks"], fmt_meta["word_count"]
    )

    return {
        "total_score": total,
        "status_label": status_label,
        "status_color": status_color,
        "breakdown": {
            "Keyword & Skill Match": (kw_score, 45.0),
            "TF-IDF Similarity": (tfidf_score, 25.0),
            "Section & Structure": (section_score, 15.0),
            "Contact & Formatting": (fmt_score, 15.0),
        },
        "matched_keywords": matched,
        "missing_keywords": missing,
        "sections": sections,
        "formatting": fmt_meta["checks"],
        "word_count": fmt_meta["word_count"],
        "recommendations": recommendations,
    }


# ==============================================================================
# 4. STREAMLIT UI & REPORT EXPORT
# ==============================================================================

def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #0B0F14;
            color: #F1F5F9;
        }
        .stApp {
            background: radial-gradient(circle at top right, rgba(244, 114, 182, 0.08), transparent 40%),
                        #0B0F14;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .ats-card {
            background: #1E1840;
            border: 1px solid #3B2F6B;
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
        }
        .hero-score {
            font-size: 3.4rem;
            font-weight: 800;
            line-height: 1;
            font-variant-numeric: tabular-nums;
            margin: 0.25rem 0;
        }
        .status-pill {
            display: inline-block;
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            border: 1px solid rgba(255,255,255,0.12);
        }
        .chip-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.5rem;
        }
        .chip-match {
            background: rgba(244, 114, 182, 0.14);
            color: #F9A8D4;
            border: 1px solid rgba(244, 114, 182, 0.35);
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .chip-miss {
            background: rgba(244, 63, 94, 0.12);
            color: #FDA4AF;
            border: 1px solid rgba(244, 63, 94, 0.32);
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .check-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.42rem 0;
            border-bottom: 1px solid #3B2F6B;
            font-size: 0.9rem;
        }
        .check-row:last-child { border-bottom: none; }
        div.stButton > button[kind="primary"] {
            background: #059669;
            border: none;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 10px;
            padding: 0.55rem 1.25rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #F472B6;
            color: #0B0F14;
        }
        .tabular { font-variant-numeric: tabular-nums; }
        
        .stApp {
            background: radial-gradient(circle at top left, rgba(236,72,153,.22), transparent 45%),
                        radial-gradient(circle at bottom right, rgba(99,102,241,.25), transparent 50%),
                        #140F2D !important;
        }
        header[data-testid="stHeader"] { background: transparent; }
        .ats-card {
            background: rgba(255,255,255,.06);
            border: 1px solid rgba(196,181,253,.25);
            border-radius: 22px;
            box-shadow: 0 8px 28px rgba(0,0,0,.25);
        }
        div.stButton > button, div.stDownloadButton > button {
            width: 100%;
            border-radius: 999px !important;
            border: 1px solid rgba(244,114,182,.5);
            padding: .7rem 1.2rem;
        }
        div.stButton > button[kind="primary"], div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg,#8B5CF6,#EC4899);
            color: #fff;
            border: none;
            box-shadow: 0 6px 20px rgba(236,72,153,.4);
        }
        [data-testid="stFileUploaderDropzone"], .stTextArea textarea {
            background: rgba(255,255,255,.07) !important;
            border-radius: 18px !important;
        }
        
        #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
        .hero { padding:1.6rem; border-radius:26px; margin-bottom:1rem;
                background:linear-gradient(135deg,#7C3AED,#DB2777); box-shadow:0 12px 34px rgba(219,39,119,.35); }
        .hero h1 { margin:0; padding:0; font-size:2rem; color:#fff; }
        .hero p { margin:.5rem 0 0; color:#FCE7F3; }
        .tags span { display:inline-block; margin:.8rem .4rem 0 0; padding:.3rem .8rem; border-radius:999px;
                     background:rgba(255,255,255,.18); color:#fff; font-size:.8rem; }
        .ring { width:170px; height:170px; border-radius:50%; margin:.8rem auto;
                display:flex; align-items:center; justify-content:center; }
        .ring div { width:136px; height:136px; border-radius:50%; background:#1E1840;
                    display:flex; align-items:center; justify-content:center; font-size:2.8rem; font-weight:800; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def generate_report_markdown(result: Dict[str, Any]) -> str:
    """Create a clean downloadable Markdown report."""
    lines = [
        "# Mini ATS Resume Checker — Report",
        "",
        f"**Overall ATS Score:** {result['total_score']} / 100 ({result['status_label']})",
        f"**Word Count:** {result['word_count']} words",
        "",
        "## Score Breakdown",
    ]
    for label, (val, mx) in result["breakdown"].items():
        lines.append(f"- **{label}:** {val} / {mx:.0f}")

    lines.extend([
        "",
        "## Matched Keywords",
        ", ".join(result["matched_keywords"]) or "None",
        "",
        "## Missing Keywords",
        ", ".join(result["missing_keywords"]) or "None",
        "",
        "## Section Checklist",
    ])
    for name, ok in result["sections"].items():
        lines.append(f"- [{'x' if ok else ' '}] {name}")

    lines.extend(["", "## Formatting & Contact Checklist"])
    for name, ok in result["formatting"].items():
        lines.append(f"- [{'x' if ok else ' '}] {name}")

    lines.extend(["", "## Actionable Recommendations"])
    for tip in result["recommendations"]:
        clean_tip = tip.replace("**", "")
        lines.append(f"- {clean_tip}")

    return "\n".join(lines) + "\n"


def render_results(result: Dict[str, Any], raw_text: str) -> None:
    """Render the hero score card, breakdown bars, chips, checklists, and export button."""
    score = result["total_score"]
    status = result["status_label"]
    color = result["status_color"]

    # Hero score + breakdown
    hero_col, break_col = st.columns([1.05, 1.95], gap="medium")
    with hero_col:
        st.markdown(
            f"""
            <div class="ats-card" style="text-align:center;">
                <div style="color:#94A3B8;font-size:0.82rem;text-transform:uppercase;letter-spacing:0.08em;font-weight:600;">
                    Overall ATS Score
                </div>
                <div class="ring" style="background:conic-gradient({color} {score}%, #3B2F6B 0);"><div style="color:{color};">{score:.0f}</div></div>
                <div class="status-pill" style="color:{color};background:{color}1A;margin-top:0.5rem;">{status}</div>
                <div style="color:#64748B;font-size:0.82rem;margin-top:0.75rem;" class="tabular">
                    {result['word_count']} words parsed
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with break_col:
        st.markdown('<div class="ats-card">', unsafe_allow_html=True)
        st.markdown("#### Score Breakdown")
        for label, (val, mx) in result["breakdown"].items():
            pct = max(0.0, min(1.0, val / mx))
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"<span style='font-size:0.9rem;color:#CBD5E1;'>{label}</span>", unsafe_allow_html=True)
            c2.markdown(f"<div style='text-align:right;font-size:0.9rem;font-weight:600;' class='tabular'>{val:.1f} / {mx:.0f}</div>", unsafe_allow_html=True)
            st.progress(pct)
        st.markdown("</div>", unsafe_allow_html=True)

    # Matched vs Missing Keywords
    kw_left, kw_right = st.columns(2, gap="medium")
    with kw_left:
        chips = "".join(f'<span class="chip-match">{k}</span>' for k in result["matched_keywords"]) or "<span style='color:#64748B;'>No matched keywords detected.</span>"
        st.markdown(
            f'<div class="ats-card"><strong>Matched Keywords ({len(result["matched_keywords"])})</strong><div class="chip-wrap">{chips}</div></div>',
            unsafe_allow_html=True,
        )
    with kw_right:
        chips = "".join(f'<span class="chip-miss">{k}</span>' for k in result["missing_keywords"]) or "<span style='color:#F9A8D4;'>None missing — great coverage!</span>"
        st.markdown(
            f'<div class="ats-card"><strong>Missing Keywords ({len(result["missing_keywords"])})</strong><div class="chip-wrap">{chips}</div></div>',
            unsafe_allow_html=True,
        )

    # Checklists
    sec_col, fmt_col = st.columns(2, gap="medium")
    with sec_col:
        rows = "".join(
            f'<div class="check-row"><span>{k}</span><span style="color:{"#F472B6" if v else "#F43F5E"};font-weight:600;">{"✓ Pass" if v else "✗ Missing"}</span></div>'
            for k, v in result["sections"].items()
        )
        st.markdown(f'<div class="ats-card"><strong>Section & Structure Checklist</strong><div style="margin-top:0.5rem;">{rows}</div></div>', unsafe_allow_html=True)

    with fmt_col:
        rows = "".join(
            f'<div class="check-row"><span>{k}</span><span style="color:{"#F472B6" if v else "#F59E0B"};font-weight:600;">{"✓ Pass" if v else "! Check"}</span></div>'
            for k, v in result["formatting"].items()
        )
        st.markdown(f'<div class="ats-card"><strong>Contact & Formatting Checklist</strong><div style="margin-top:0.5rem;">{rows}</div></div>', unsafe_allow_html=True)

    # Recommendations
    st.markdown('<div class="ats-card">', unsafe_allow_html=True)
    st.markdown("#### Actionable Recommendations")
    for tip in result["recommendations"]:
        st.markdown(f"- {tip}")
    st.markdown("</div>", unsafe_allow_html=True)

    # Actions row: Download report + extracted preview
    report_md = generate_report_markdown(result)
    st.download_button(
        label="Download ATS Report (.md)",
        data=report_md,
        file_name="ats_resume_report.md",
        mime="text/markdown",
    )

    with st.expander("Preview Extracted Resume Text"):
        st.text_area("Parsed text seen by the ATS:", value=raw_text, height=240, disabled=True, label_visibility="collapsed")


def analyzer_page() -> None:
    if "jd_text" not in st.session_state:
        st.session_state["jd_text"] = ""
    if "sample_resume" not in st.session_state:
        st.session_state["sample_resume"] = ""

    # Header
    h_left, h_right = st.columns([3.2, 1])
    with h_left:
        st.markdown(
            '''<div class="hero"><h1>✨ Mini ATS Resume Checker</h1>
            <p>Check how well your resume matches a job in seconds.</p>
            <div class="tags"><span>🎯 Keyword match</span><span>📊 Score out of 100</span><span>💡 Smart tips</span></div></div>''',
            unsafe_allow_html=True,
        )
    with h_right:
        st.write("")
        if st.button("Load Sample Data", use_container_width=True):
            st.session_state["sample_resume"] = SAMPLE_RESUME
            st.session_state["jd_text"] = SAMPLE_JD
            st.rerun()

    # Input columns
    in_left, in_right = st.columns(2, gap="medium")
    with in_left:
        uploaded_file = st.file_uploader(
            "Upload Resume (.pdf, .docx, .txt)",
            type=["pdf", "docx", "txt"],
        )
        if not uploaded_file and st.session_state["sample_resume"]:
            st.info("Sample resume loaded. Click **Analyze Resume** below (or upload your own file to override).")

    with in_right:
        jd_input = st.text_area(
            "Paste Job Description",
            value=st.session_state["jd_text"],
            height=155,
            placeholder="Paste the full job description here...",
        )
        st.session_state["jd_text"] = jd_input

    analyze_clicked = st.button("Analyze Resume", type="primary")

    if analyze_clicked:
        resume_text = ""
        try:
            if uploaded_file is not None:
                resume_text = extract_text_from_file(uploaded_file)
            elif st.session_state["sample_resume"]:
                resume_text = st.session_state["sample_resume"]
            else:
                st.warning("Please upload a resume file or click **Load Sample Data** first.")
                return

            if not jd_input.strip():
                st.warning("Please paste a target job description first.")
                return

            with st.spinner("Analyzing resume against job description..."):
                result = analyze_resume(resume_text, jd_input)

            st.markdown("---")
            render_results(result, resume_text)

        except ValueError as err:
            st.error(str(err))
        except Exception as err:
            st.error(f"Unexpected error while analyzing: {err}")


JOBS = {
    "🐍 Python Developer": "Python developer. Skills: Python, SQL, Git, GitHub, REST APIs, JSON, Docker, Linux, debugging, unit testing, documentation.",
    "🌐 Web Developer": "Web developer. Skills: HTML, CSS, JavaScript, TypeScript, React, Node.js, Git, GitHub, REST APIs, MongoDB, Tailwind CSS.",
    "📊 Data Analyst": "Data analyst. Skills: Python, SQL, pandas, NumPy, matplotlib, data analysis, CSV, MySQL, documentation.",
    "🤖 AI / ML Intern": "AI intern. Skills: Python, machine learning, deep learning, NLP, scikit-learn, TensorFlow, PyTorch, pandas, NumPy, Git.",
    "🛡️ Cyber Security": "Cyber security intern. Skills: cybersecurity, networking, cryptography, OWASP, Linux, Python, bash, documentation.",
}
PAGES = ["🏠 Home", "🔍 Analyze", "💼 Jobs", "📝 Builder", "📚 Guide"]


def go(page: str, jd: str = "") -> None:
    st.session_state["page"] = page
    if jd:
        st.session_state["jd_text"] = jd


def home_page() -> None:
    st.markdown('<div class="hero"><h1>✨ Mini ATS Pro</h1><p>Analyze, build and improve your resume in one place.</p></div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (big, small) in zip(cols, [("100", "Point score"), ("5", "Job templates"), ("3", "File types")]):
        col.metric(small, big)
    st.button("🚀 Check my resume", type="primary", on_click=go, args=("🔍 Analyze",))
    st.button("💼 Browse job templates", on_click=go, args=("💼 Jobs",))
    st.button("📝 Build a new resume", on_click=go, args=("📝 Builder",))


def jobs_page() -> None:
    st.subheader("💼 Job Library")
    for title, jd in JOBS.items():
        with st.expander(title):
            st.write(jd)
            st.button("Use this job", key=title, on_click=go, args=("🔍 Analyze", jd))


def builder_page() -> None:
    st.subheader("📝 Resume Builder")
    name = st.text_input("Full name")
    contact = st.text_input("Email, phone, GitHub / LinkedIn")
    parts = {h: st.text_area(h) for h in ["Summary", "Education", "Skills", "Projects", "Experience"]}
    if name:
        text = f"{name}\n{contact}\n\n" + "\n\n".join(f"{h}\n{v}" for h, v in parts.items() if v)
        st.download_button("⬇️ Download resume (.txt)", text, file_name="my_resume.txt")
    else:
        st.info("Apna naam likhein, phir download button aayega.")


def guide_page() -> None:
    st.subheader("📚 Resume Guide")
    tips = ["Email and phone at the top", "Clear headings: Education, Skills, Projects",
            "Bullet points for projects", "Real numbers, e.g. 30 users", "200 to 1,200 words",
            "Keywords from the job, only if true"]
    done = sum(st.checkbox(t, key=t) for t in tips)
    st.progress(done / len(tips))
    st.write(f"**{done}/{len(tips)}** done")
    with st.expander("How is the score calculated?"):
        st.write("Keywords 45, TF-IDF similarity 25, Sections 15, Contact and formatting 15.")


def main() -> None:
    st.set_page_config(page_title="Mini ATS Pro", page_icon="📄", layout="wide")
    inject_custom_css()
    st.session_state.setdefault("jd_text", "")
    page = st.radio("Menu", PAGES, key="page", horizontal=True, label_visibility="collapsed")
    {PAGES[0]: home_page, PAGES[1]: analyzer_page, PAGES[2]: jobs_page,
     PAGES[3]: builder_page, PAGES[4]: guide_page}[page]()


if __name__ == "__main__":
    main()
