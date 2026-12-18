"""Orchestrator that routes analysis to Azure AI Foundry or local NLP fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from src.foundry_analyzer import FoundryConfig, analyze_with_foundry
from src.local_analyzer import AnalysisResult, analyze_locally
from src.pdf_parser import ParsedResume

load_dotenv()


@dataclass
class MatchOutcome:
    """Analysis result paired with an optional fallback notice."""

    result: AnalysisResult
    fallback_notice: str | None = None


def load_foundry_config_from_env() -> FoundryConfig:
    """Read optional Azure AI Foundry credentials from environment variables."""
    return FoundryConfig(
        endpoint=os.getenv("AZURE_FOUNDRY_ENDPOINT", ""),
        api_key=os.getenv("AZURE_FOUNDRY_API_KEY", ""),
        model=os.getenv("AZURE_FOUNDRY_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
    )


def match_resume_to_job(
    resume: ParsedResume,
    job_description: str,
    use_foundry: bool = True,
    foundry_config: FoundryConfig | None = None,
) -> MatchOutcome:
    """Run compatibility analysis using Azure Foundry if enabled/configured, else local NLP."""
    if not job_description or not job_description.strip():
        raise ValueError("Please paste a job description before running the analysis.")

    config = foundry_config or load_foundry_config_from_env()

    if use_foundry and config.is_configured:
        try:
            result = analyze_with_foundry(resume, job_description, config)
            return MatchOutcome(result=result)
        except Exception as exc:
            local_result = analyze_locally(resume, job_description)
            return MatchOutcome(
                result=local_result,
                fallback_notice=(
                    f"Azure AI Foundry request failed ({exc}). "
                    "Automatically switched to Local NLP & TF-IDF analysis."
                ),
            )

    local_result = analyze_locally(resume, job_description)
    return MatchOutcome(result=local_result)
