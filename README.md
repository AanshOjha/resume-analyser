# AI-Powered Resume Analyzer & Job Matcher

A lightweight, clean B.Tech CSE mini-project built with **Python** and **Streamlit** that evaluates how well a candidate's PDF resume matches a target job description and provides actionable improvement suggestions.

It supports a **hybrid engine**:
- **Offline Local NLP & TF-IDF Mode (Default / Zero API Keys Required)**: Runs 100% locally using custom TF-IDF cosine similarity, skill extraction, and resume structure scoring.
- **Azure AI Foundry Mode (Optional)**: Connects to an Azure AI Foundry model deployment (e.g., `gpt-4o-mini`, `Phi-4`, etc.) via an OpenAI-compatible endpoint for semantic evaluation, with automatic fallback to local NLP if unavailable.

---

## Project Structure

```text
mini-project-resume-analyser/
├── app.py                              # Minimal Streamlit dashboard UI
├── requirements.txt                    # Python dependencies
├── .env.example                        # Optional Azure AI Foundry config template
├── .streamlit/
│   └── config.toml                     # Clean light theme configuration
├── src/
│   ├── __init__.py
│   ├── pdf_parser.py                   # PDF text extraction & section/contact parsing
│   ├── local_analyzer.py               # Offline TF-IDF cosine similarity & skill matcher
│   ├── foundry_analyzer.py             # Azure AI Foundry OpenAI-compatible integration
│   └── matcher.py                      # Hybrid orchestrator with automatic fallback
├── sample_data/
│   ├── sample_resume.pdf               # Sample PDF resume for testing
│   ├── sample_resume.txt               # Plain-text version of the sample resume
│   └── sample_job_description.txt      # Sample job description for testing
└── tests/
    └── test_analyzer.py                # Automated unit tests
```

---

## Setup & Run Instructions

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run the Application

```powershell
streamlit run app.py
```

The dashboard will open in your browser (typically at `http://localhost:8501`).

### 4. Quick Demo (No Setup Needed)

1. Click **"Load Sample Resume & JD"** in the left sidebar.
2. Click **"Analyze Compatibility"**.
3. Review the Compatibility Score, Skill Match breakdown, Missing Skills, Actionable Suggestions, and Resume Snapshot.

---

## Optional: Enable Azure AI Foundry Models

You can run the project completely offline without any keys. To enable semantic analysis using an **Azure AI Foundry** model:

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Fill in your Azure AI Foundry details in `.env` (or enter them directly in the app sidebar):
   ```env
   AZURE_FOUNDRY_ENDPOINT=https://<your-resource>.services.ai.azure.com/models
   AZURE_FOUNDRY_API_KEY=<your-api-key>
   AZURE_FOUNDRY_MODEL=gpt-4o-mini
   ```

If the Azure AI Foundry call fails or no credentials are set, the app automatically falls back to the offline Local NLP engine.

---

## Running Unit Tests

```powershell
pytest -v
```
