"""Offline NLP & TF-IDF resume-to-job-description analyzer (no external API required)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.pdf_parser import ParsedResume

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "you", "your", "we", "our", "they", "their", "this", "these",
        "those", "can", "could", "should", "would", "may", "might", "must", "not",
        "but", "if", "into", "about", "over", "under", "using", "use", "used", "work",
        "working", "team", "role", "candidate", "ability", "strong", "good", "excellent",
        "knowledge", "understanding", "experience", "years", "year", "plus", "etc",
        "including", "related", "field", "degree", "required", "preferred", "skills",
        "looking", "join", "build", "develop", "developing", "software", "engineer",
    }
)

# Curated technical and engineering skills common in CS/IT job descriptions.
SKILL_CATALOG: tuple[str, ...] = (
    "python", "java", "c", "c++", "c#", "javascript", "typescript", "go", "rust", "sql",
    "html", "css", "react", "next.js", "angular", "vue", "node.js", "express",
    "django", "flask", "fastapi", "streamlit", "spring boot", ".net",
    "postgresql", "mysql", "mongodb", "sqlite", "redis", "firebase",
    "aws", "azure", "azure ai foundry", "gcp", "docker", "kubernetes", "terraform",
    "git", "github", "gitlab", "ci/cd", "github actions", "linux",
    "rest api", "graphql", "microservices", "system design", "oop",
    "data structures", "algorithms", "dbms", "operating systems", "computer networks",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "scikit-learn", "pandas", "numpy", "pytorch", "tensorflow", "langchain",
    "llm", "generative ai", "rag", "prompt engineering", "openai",
    "pytest", "unit testing", "agile", "scrum", "power bi", "tableau", "excel",
)


@dataclass
class AnalysisResult:
    """Unified result produced by either Azure Foundry or the local NLP engine."""

    engine: str
    overall_score: int
    skill_score: int
    similarity_score: int
    completeness_score: int
    matched_skills: list[str]
    missing_skills: list[str]
    extra_resume_skills: list[str]
    suggestions: list[str]
    summary: str


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9+#.]{2,}", text.lower())
    return [t for t in tokens if t not in STOPWORDS and not t.isdigit()]


def compute_tfidf_cosine(text_a: str, text_b: str) -> float:
    """Compute cosine similarity between two documents using smoothed TF-IDF."""
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)
    if not tokens_a or not tokens_b:
        return 0.0

    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)
    vocab = set(tf_a) | set(tf_b)

    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}
    for term in vocab:
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf = math.log((2 + 1) / (df + 1)) + 1.0
        vec_a[term] = (tf_a.get(term, 0) / len(tokens_a)) * idf
        vec_b[term] = (tf_b.get(term, 0) / len(tokens_b)) * idf

    dot = sum(vec_a[t] * vec_b[t] for t in vocab)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _contains_skill(text_lower: str, skill: str) -> bool:
    escaped = re.escape(skill)
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, text_lower) is not None


def extract_skills(text: str) -> list[str]:
    """Return canonical skills from SKILL_CATALOG found in the given text."""
    text_lower = text.lower()
    found: list[str] = []
    for skill in SKILL_CATALOG:
        if _contains_skill(text_lower, skill):
            found.append(skill)
    return found


def _extract_fallback_keywords(job_description: str, limit: int = 8) -> list[str]:
    """If few catalog skills appear in a JD, extract top meaningful JD terms."""
    counts = Counter(_tokenize(job_description))
    return [term for term, _ in counts.most_common(limit)]


def _compute_completeness_score(resume: ParsedResume) -> tuple[int, list[str]]:
    """Score resume structure, contact info, length, and measurable impact."""
    score = 0
    tips: list[str] = []

    essential_sections = ("Education", "Skills", "Projects", "Experience")
    present = [s for s in essential_sections if s in resume.detected_sections]
    score += int((len(present) / len(essential_sections)) * 50)

    missing_sections = [s for s in essential_sections if s not in resume.detected_sections]
    if missing_sections:
        tips.append(
            f"Add or clearly label standard section headers: {', '.join(missing_sections)}."
        )

    if resume.email and resume.phone:
        score += 15
    else:
        tips.append("Include both a professional email address and phone number at the top.")

    if resume.links:
        score += 10
    else:
        tips.append("Add clickable GitHub and LinkedIn profile links to verify your projects.")

    metrics = re.findall(r"\b\d+(?:\.\d+)?%|\b\d{2,}\+?\b", resume.clean_text)
    if len(metrics) >= 3:
        score += 15
    else:
        tips.append(
            "Quantify achievements with numbers and percentages "
            "(e.g., 'Improved API response time by 35%' or 'Built 3 REST services')."
        )

    if 180 <= resume.word_count <= 850:
        score += 10
    elif resume.word_count < 180:
        tips.append(
            "Your resume looks brief. Expand project descriptions with tools used and outcomes."
        )
    else:
        score += 5
        tips.append(
            "Your resume is quite long; keep it concise (1 page for freshers, ~400-700 words)."
        )

    return min(score, 100), tips


def analyze_locally(resume: ParsedResume, job_description: str) -> AnalysisResult:
    """Analyze resume compatibility against a job description offline."""
    jd_skills = extract_skills(job_description)
    resume_skills = extract_skills(resume.clean_text)
    resume_skill_set = set(resume_skills)

    if jd_skills:
        matched = [s for s in jd_skills if s in resume_skill_set]
        missing = [s for s in jd_skills if s not in resume_skill_set]
        skill_score = int(round((len(matched) / len(jd_skills)) * 100))
    else:
        # Fallback to top JD terms when JD uses domain-specific vocabulary outside catalog.
        jd_terms = _extract_fallback_keywords(job_description, limit=10)
        resume_tokens = set(_tokenize(resume.clean_text))
        matched = [t for t in jd_terms if t in resume_tokens]
        missing = [t for t in jd_terms if t not in resume_tokens]
        skill_score = int(round((len(matched) / max(len(jd_terms), 1)) * 100))

    extra_skills = [s for s in resume_skills if s not in set(jd_skills)]

    raw_cosine = compute_tfidf_cosine(resume.clean_text, job_description)
    # Rescale typical resume-JD cosine similarity (0.08 - 0.55) into a 0 - 100 score.
    similarity_score = min(100, int(round(raw_cosine * 185)))

    completeness_score, structure_tips = _compute_completeness_score(resume)

    overall_score = int(
        round(0.55 * skill_score + 0.30 * similarity_score + 0.15 * completeness_score)
    )
    overall_score = max(0, min(100, overall_score))

    suggestions: list[str] = []
    if missing:
        top_missing = ", ".join(missing[:6])
        suggestions.append(
            f"Highlight or build experience with missing job-relevant skills: {top_missing}."
        )
    if similarity_score < 60:
        suggestions.append(
            "Mirror key terminology from the job description in your project bullets "
            "and technical summary so ATS keyword scanners rank your profile higher."
        )
    suggestions.extend(structure_tips)

    if not suggestions:
        suggestions.append(
            "Strong alignment! Tailor your top 2 project bullets to emphasize the exact "
            "business impact requested in the job description."
        )

    if overall_score >= 75:
        verdict = "Strong match"
    elif overall_score >= 50:
        verdict = "Moderate match"
    else:
        verdict = "Needs tailoring"

    summary = (
        f"{verdict} ({overall_score}%): Matched {len(matched)} of "
        f"{len(matched) + len(missing)} key job requirements using offline TF-IDF & skill analysis."
    )

    return AnalysisResult(
        engine="Local NLP & TF-IDF (Offline)",
        overall_score=overall_score,
        skill_score=skill_score,
        similarity_score=similarity_score,
        completeness_score=completeness_score,
        matched_skills=matched,
        missing_skills=missing,
        extra_resume_skills=extra_skills[:12],
        suggestions=suggestions[:6],
        summary=summary,
    )
