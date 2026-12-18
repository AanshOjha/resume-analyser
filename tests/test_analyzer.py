"""Unit tests for PDF parsing, local NLP matching, and Foundry fallback behavior."""

from __future__ import annotations

import io
from pathlib import Path

from fpdf import FPDF

from src.foundry_analyzer import FoundryConfig, _parse_json_payload, analyze_with_foundry
from src.local_analyzer import analyze_locally, compute_tfidf_cosine, extract_skills
from src.matcher import match_resume_to_job
from src.pdf_parser import extract_resume_from_pdf


def _make_pdf_bytes(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in text.splitlines():
        pdf.cell(0, 7, text=line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def test_pdf_extraction_parses_sections_and_contact() -> None:
    sample_text = (
        "Riya Verma\n"
        "riya.verma@example.com | +91-9811122233\n"
        "github.com/riyaverma\n"
        "EDUCATION\n"
        "B.Tech Computer Science\n"
        "SKILLS\n"
        "Python, SQL, Docker, FastAPI\n"
        "PROJECTS\n"
        "Built a REST API service reducing latency by 30%\n"
    )
    pdf_bytes = _make_pdf_bytes(sample_text)
    parsed = extract_resume_from_pdf(io.BytesIO(pdf_bytes))

    assert parsed.page_count == 1
    assert parsed.email == "riya.verma@example.com"
    assert "github.com/riyaverma" in parsed.links
    assert "Education" in parsed.detected_sections
    assert "Skills" in parsed.detected_sections
    assert "Projects" in parsed.detected_sections


def test_tfidf_cosine_prefers_related_text() -> None:
    jd = "Looking for Python FastAPI developer with PostgreSQL and Docker experience."
    close_resume = "Python developer experienced in FastAPI, PostgreSQL, and Docker containers."
    unrelated_resume = "Graphic designer skilled in Photoshop, typography, and print layout."

    assert compute_tfidf_cosine(close_resume, jd) > compute_tfidf_cosine(unrelated_resume, jd)


def test_extract_skills_handles_special_tokens() -> None:
    skills = extract_skills("Proficient in Python, C++, REST API, CI/CD, and PostgreSQL.")
    assert "python" in skills
    assert "c++" in skills
    assert "rest api" in skills
    assert "ci/cd" in skills
    assert "postgresql" in skills


def test_local_analysis_returns_scores_and_missing_skills() -> None:
    sample_text = (
        "Alex Kumar\n"
        "alex@example.com | +91-9988776655\n"
        "EDUCATION\nB.Tech CSE\n"
        "SKILLS\nPython, Flask, SQL, Git\n"
        "PROJECTS\nBuilt 2 web apps improving speed by 25%\n"
    )
    parsed = extract_resume_from_pdf(_make_pdf_bytes(sample_text))
    jd = "Required: Python, Flask, SQL, Git, Docker, Kubernetes, Azure."

    result = analyze_locally(parsed, jd)
    assert 0 <= result.overall_score <= 100
    assert "python" in result.matched_skills
    assert "docker" in result.missing_skills
    assert "kubernetes" in result.missing_skills
    assert len(result.suggestions) >= 1


def test_matcher_falls_back_gracefully_without_foundry_credentials() -> None:
    sample_pdf = Path(__file__).resolve().parent.parent / "sample_data" / "sample_resume.pdf"
    sample_jd = Path(__file__).resolve().parent.parent / "sample_data" / "sample_job_description.txt"

    parsed = extract_resume_from_pdf(sample_pdf)
    outcome = match_resume_to_job(
        resume=parsed,
        job_description=sample_jd.read_text(encoding="utf-8"),
        use_foundry=True,
        foundry_config=FoundryConfig(endpoint="", api_key=""),
    )

    assert outcome.fallback_notice is None
    assert "Local NLP" in outcome.result.engine
    assert outcome.result.overall_score >= 50


def test_foundry_json_parser_and_error_fallback(monkeypatch) -> None:
    payload = _parse_json_payload('```json\n{"overall_score": 88, "suggestions": ["Add Docker"]}\n```')
    assert payload["overall_score"] == 88

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated network outage")

    monkeypatch.setattr("src.matcher.analyze_with_foundry", _boom)

    sample_pdf = Path(__file__).resolve().parent.parent / "sample_data" / "sample_resume.pdf"
    sample_jd = Path(__file__).resolve().parent.parent / "sample_data" / "sample_job_description.txt"
    parsed = extract_resume_from_pdf(sample_pdf)

    outcome = match_resume_to_job(
        resume=parsed,
        job_description=sample_jd.read_text(encoding="utf-8"),
        use_foundry=True,
        foundry_config=FoundryConfig(
            endpoint="https://demo.services.ai.azure.com/models",
            api_key="dummy-key",
            model="gpt-4o-mini",
        ),
    )

    assert outcome.fallback_notice is not None
    assert "Local NLP" in outcome.result.engine
    assert outcome.result.overall_score >= 50


def test_foundry_analyzer_parses_mocked_response(monkeypatch) -> None:
    class _FakeMsg:
        content = (
            '{"overall_score": 82, "skill_score": 85, "similarity_score": 78, '
            '"completeness_score": 80, "matched_skills": ["python", "fastapi"], '
            '"missing_skills": ["kubernetes"], "extra_resume_skills": ["c++"], '
            '"suggestions": ["Add Kubernetes deployment example."], '
            '"summary": "Strong backend Python fit."}'
        )

    class _FakeChoice:
        message = _FakeMsg()

    class _FakeResp:
        choices = [_FakeChoice()]

    class _FakeCompletions:
        @staticmethod
        def create(**kwargs):
            return _FakeResp()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeClient:
        chat = _FakeChat()

    monkeypatch.setattr(
        "src.foundry_analyzer._build_client",
        lambda cfg: (_FakeClient(), cfg.model),
    )

    sample_pdf = Path(__file__).resolve().parent.parent / "sample_data" / "sample_resume.pdf"
    parsed = extract_resume_from_pdf(sample_pdf)
    result = analyze_with_foundry(
        parsed,
        "Looking for Python FastAPI and Kubernetes engineer.",
        FoundryConfig(
            endpoint="https://demo.services.ai.azure.com/models",
            api_key="dummy-key",
            model="gpt-4o-mini",
        ),
    )

    assert result.engine == "Azure AI Foundry (gpt-4o-mini)"
    assert result.overall_score == 82
    assert "python" in result.matched_skills
    assert "kubernetes" in result.missing_skills
