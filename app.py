"""Streamlit dashboard for AI-Powered Resume Analyzer & Job Matcher."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from src.foundry_analyzer import FoundryConfig
from src.local_analyzer import AnalysisResult
from src.matcher import load_foundry_config_from_env, match_resume_to_job
from src.pdf_parser import ParsedResume, extract_resume_from_pdf

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PDF = BASE_DIR / "sample_data" / "sample_resume.pdf"
SAMPLE_JD = BASE_DIR / "sample_data" / "sample_job_description.txt"

st.set_page_config(
    page_title="Resume Analyzer & Job Matcher",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
    }
    .card-muted {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
    .card-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.65rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 500;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.25rem 0 0.45rem 0;
        line-height: 1.1;
    }
    .score-hero {
        font-size: 2.75rem;
        font-weight: 700;
        line-height: 1;
        margin: 0.35rem 0 0.5rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }
    .badge-match {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .badge-miss {
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }
    .badge-neutral {
        background-color: #F1F5F9;
        color: #334155;
        border: 1px solid #E2E8F0;
    }
    .badge-engine {
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        font-size: 0.75rem;
    }
    .suggestion-item {
        padding: 0.7rem 0.85rem;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        background-color: #F8FAFC;
        margin-bottom: 0.55rem;
        font-size: 0.92rem;
        color: #1E293B;
        line-height: 1.45;
    }
    .meta-row {
        font-size: 0.88rem;
        color: #334155;
        margin-bottom: 0.45rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _render_badges(items: list[str], css_class: str, empty_text: str) -> str:
    if not items:
        return f'<span style="color:#64748B;font-size:0.88rem;">{html.escape(empty_text)}</span>'
    return "".join(f'<span class="badge {css_class}">{html.escape(item)}</span>' for item in items)


def _score_color(score: int) -> str:
    if score >= 75:
        return "#059669"
    if score >= 50:
        return "#D97706"
    return "#DC2626"


def _render_results(parsed: ParsedResume, result: AnalysisResult) -> None:
    st.markdown("### Analysis Report")

    hero_col, metrics_col = st.columns([1.2, 2.0], gap="medium")

    with hero_col:
        color = _score_color(result.overall_score)
        st.markdown(
            f"""
            <div class="card">
                <div class="kpi-label">Compatibility Score</div>
                <div class="score-hero" style="color:{color};">{result.overall_score}%</div>
                <span class="badge badge-engine">{html.escape(result.engine)}</span>
                <p style="margin-top:0.85rem;margin-bottom:0;font-size:0.92rem;color:#334155;line-height:1.5;">
                    {html.escape(result.summary)}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with metrics_col:
        m1, m2, m3 = st.columns(3, gap="small")
        metrics = [
            (m1, "Skill Match", result.skill_score),
            (m2, "Keyword Similarity", result.similarity_score),
            (m3, "Completeness", result.completeness_score),
        ]
        for col, label, val in metrics:
            with col:
                st.markdown(
                    f"""
                    <div class="card">
                        <div class="kpi-label">{label}</div>
                        <div class="kpi-value">{val}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(val / 100)

    skill_col1, skill_col2 = st.columns(2, gap="medium")
    with skill_col1:
        matched_html = _render_badges(
            result.matched_skills, "badge-match", "No direct skill matches detected."
        )
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Matched Skills ({len(result.matched_skills)})</div>
                <div>{matched_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with skill_col2:
        missing_html = _render_badges(
            result.missing_skills, "badge-miss", "No missing core skills identified."
        )
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Missing / Recommended Skills ({len(result.missing_skills)})</div>
                <div>{missing_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if result.extra_resume_skills:
        extra_html = _render_badges(result.extra_resume_skills, "badge-neutral", "")
        st.markdown(
            f"""
            <div class="card-muted">
                <div class="card-title">Additional Resume Skills</div>
                <div>{extra_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    sug_col, snap_col = st.columns([1.8, 1.0], gap="medium")
    with sug_col:
        items_html = "".join(
            f'<div class="suggestion-item"><strong>{idx}.</strong> {html.escape(tip)}</div>'
            for idx, tip in enumerate(result.suggestions, start=1)
        )
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Actionable Suggestions</div>
                {items_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with snap_col:
        sections_str = ", ".join(parsed.detected_sections) if parsed.detected_sections else "None detected"
        links_str = ", ".join(parsed.links) if parsed.links else "Not found"
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Resume Snapshot</div>
                <div class="meta-row"><strong>Pages:</strong> {parsed.page_count}</div>
                <div class="meta-row"><strong>Word Count:</strong> {parsed.word_count}</div>
                <div class="meta-row"><strong>Email:</strong> {html.escape(parsed.email or "Not found")}</div>
                <div class="meta-row"><strong>Phone:</strong> {html.escape(parsed.phone or "Not found")}</div>
                <div class="meta-row"><strong>Links:</strong> {html.escape(links_str)}</div>
                <div class="meta-row"><strong>Sections:</strong> {html.escape(sections_str)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    if "use_sample" not in st.session_state:
        st.session_state.use_sample = False
    if "jd_text" not in st.session_state:
        st.session_state.jd_text = ""

    env_config = load_foundry_config_from_env()

    with st.sidebar:
        st.markdown("### Engine Configuration")
        mode = st.radio(
            "Analysis Mode",
            options=["Auto (Azure Foundry + Local Fallback)", "Local Offline NLP Only"],
            index=0,
        )
        use_foundry = mode.startswith("Auto")

        with st.expander("Azure AI Foundry (Optional)", expanded=False):
            endpoint = st.text_input(
                "Foundry Endpoint",
                value=env_config.endpoint,
                placeholder="https://<resource>.services.ai.azure.com/models",
            )
            api_key = st.text_input(
                "API Key",
                value=env_config.api_key,
                type="password",
                placeholder="Optional — leave blank for offline mode",
            )
            model_name = st.text_input(
                "Model / Deployment",
                value=env_config.model,
                placeholder="gpt-4o-mini",
            )

        foundry_cfg = FoundryConfig(endpoint=endpoint, api_key=api_key, model=model_name)
        if use_foundry and foundry_cfg.is_configured:
            st.success("Azure AI Foundry configured")
        else:
            st.info("Running in Offline Local NLP mode (no API key required)")

        st.divider()
        st.markdown("### Quick Demo")
        if st.button("Load Sample Resume & JD", use_container_width=True):
            if SAMPLE_PDF.exists() and SAMPLE_JD.exists():
                st.session_state.use_sample = True
                st.session_state.jd_text = SAMPLE_JD.read_text(encoding="utf-8")
                st.rerun()
            else:
                st.warning("Sample files not found in sample_data/.")

    st.markdown("## AI-Powered Resume Analyzer & Job Matcher")
    st.markdown(
        "<p style='color:#475569;margin-top:-0.4rem;margin-bottom:1.5rem;'>"
        "Upload your PDF resume and paste a target job description to measure compatibility "
        "and receive actionable recommendations."
        "</p>",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="medium")

    with col_left:
        st.markdown('<div class="card-title">1. Upload Resume (PDF)</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a PDF resume",
            type=["pdf"],
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            st.session_state.use_sample = False
        elif st.session_state.use_sample and SAMPLE_PDF.exists():
            st.caption(f"Loaded sample file: `{SAMPLE_PDF.name}`")

    with col_right:
        st.markdown('<div class="card-title">2. Paste Job Description</div>', unsafe_allow_html=True)
        jd_input = st.text_area(
            "Job Description",
            key="jd_text",
            height=180,
            placeholder="Paste the job responsibilities, required skills, and qualifications here...",
            label_visibility="collapsed",
        )

    analyze_clicked = st.button("Analyze Compatibility", type="primary", use_container_width=True)

    if analyze_clicked:
        pdf_source = uploaded_file if uploaded_file is not None else (
            SAMPLE_PDF if st.session_state.use_sample and SAMPLE_PDF.exists() else None
        )
        if pdf_source is None:
            st.error("Please upload a PDF resume or click 'Load Sample Resume & JD' in the sidebar.")
            return
        if not jd_input.strip():
            st.error("Please paste a job description to compare against your resume.")
            return

        with st.spinner("Analyzing resume and job description..."):
            try:
                parsed_resume = extract_resume_from_pdf(pdf_source)
                outcome = match_resume_to_job(
                    resume=parsed_resume,
                    job_description=jd_input,
                    use_foundry=use_foundry,
                    foundry_config=foundry_cfg,
                )
            except ValueError as exc:
                st.error(str(exc))
                return

        if outcome.fallback_notice:
            st.warning(outcome.fallback_notice)

        _render_results(parsed_resume, outcome.result)


if __name__ == "__main__":
    main()
