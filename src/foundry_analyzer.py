"""Azure AI Foundry model integration for semantic resume analysis."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from openai import AzureOpenAI, OpenAI

from src.local_analyzer import AnalysisResult
from src.pdf_parser import ParsedResume


@dataclass
class FoundryConfig:
    """Connection settings for an Azure AI Foundry model deployment."""

    endpoint: str
    api_key: str
    model: str = "gpt-4o-mini"
    api_version: str = "2024-10-21"

    @property
    def is_configured(self) -> bool:
        return bool(self.endpoint.strip() and self.api_key.strip() and self.model.strip())


def _build_client(config: FoundryConfig) -> tuple[OpenAI | AzureOpenAI, str]:
    """Create the appropriate OpenAI-compatible client for a Foundry endpoint."""
    endpoint = config.endpoint.strip().rstrip("/")
    # Strip trailing /chat/completions if pasted from portal code snippets.
    endpoint = re.sub(r"/chat/completions$", "", endpoint, flags=re.IGNORECASE)

    if ".services.ai.azure.com" in endpoint and "/models" not in endpoint and "/openai" not in endpoint:
        endpoint = f"{endpoint}/models"

    if "/models" in endpoint or "/openai/v1" in endpoint:
        client = OpenAI(base_url=endpoint, api_key=config.api_key.strip())
        return client, config.model.strip()

    # Classic Azure OpenAI / Cognitive Services resource endpoint.
    base_endpoint = re.sub(r"/openai/deployments/.*$", "", endpoint, flags=re.IGNORECASE)
    client = AzureOpenAI(
        azure_endpoint=base_endpoint,
        api_key=config.api_key.strip(),
        api_version=config.api_version,
    )
    return client, config.model.strip()


def _parse_json_payload(raw_content: str) -> dict:
    """Parse JSON from model output, handling optional markdown code fences."""
    cleaned = raw_content.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    return json.loads(cleaned)


def _clamp_int(value: object, default: int = 50) -> int:
    try:
        num = int(round(float(value)))  # type: ignore[arg-type]
        return max(0, min(100, num))
    except (TypeError, ValueError):
        return default


def analyze_with_foundry(
    resume: ParsedResume,
    job_description: str,
    config: FoundryConfig,
) -> AnalysisResult:
    """Analyze resume-to-JD compatibility using an Azure AI Foundry model."""
    if not config.is_configured:
        raise ValueError("Azure AI Foundry endpoint, API key, and model name are required.")

    client, model_name = _build_client(config)

    system_prompt = (
        "You are a concise, objective technical recruiter and ATS resume reviewer. "
        "Compare the candidate resume against the job description and return ONLY valid JSON "
        "with this exact schema:\n"
        "{\n"
        '  "overall_score": <int 0-100>,\n'
        '  "skill_score": <int 0-100>,\n'
        '  "similarity_score": <int 0-100>,\n'
        '  "completeness_score": <int 0-100>,\n'
        '  "matched_skills": [<string>, ...],\n'
        '  "missing_skills": [<string>, ...],\n'
        '  "extra_resume_skills": [<string>, ...],\n'
        '  "suggestions": [<4 to 6 specific, actionable improvement bullet strings>],\n'
        '  "summary": "<1-2 sentence objective compatibility summary>"\n'
        "}"
    )

    user_prompt = (
        f"JOB DESCRIPTION:\n{job_description.strip()[:5000]}\n\n"
        f"RESUME TEXT:\n{resume.clean_text[:7000]}"
    )

    response = client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = response.choices[0].message.content or ""
    data = _parse_json_payload(content)

    return AnalysisResult(
        engine=f"Azure AI Foundry ({model_name})",
        overall_score=_clamp_int(data.get("overall_score")),
        skill_score=_clamp_int(data.get("skill_score")),
        similarity_score=_clamp_int(data.get("similarity_score")),
        completeness_score=_clamp_int(data.get("completeness_score")),
        matched_skills=[str(s) for s in data.get("matched_skills", [])][:20],
        missing_skills=[str(s) for s in data.get("missing_skills", [])][:20],
        extra_resume_skills=[str(s) for s in data.get("extra_resume_skills", [])][:15],
        suggestions=[str(s) for s in data.get("suggestions", [])][:6],
        summary=str(data.get("summary", "Analysis completed via Azure AI Foundry.")),
    )
