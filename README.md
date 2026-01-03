# Video Analyser

Validates whether a Hercules test run executed as planned by comparing:
- The agent’s planning log (thoughts/steps)
- The video evidence of the run
- The final test output

The agent parses the plan from logs via an LLM, segments videos into clips, labels each clip with a short action phrase using a vision model, and aligns the labeled clips with the planned steps. It flags deviations when claimed actions are not visible in the video and summarizes results in a concise table.

## Repository Structure
```text
testzeus/
├─ main.py                        # Streamlit UI entrypoint
├─ requirements.txt               # Python dependencies
├─ README.md                      # This file
├─ configs/
│  ├─ config.py                   # Central configuration (models, fps, clip length, etc.)
│  └─ prompt.py                   # Prompt templates for text and vision LLMs
├─ src/
│  ├─ __init__.py
│  ├─ models.py                   # Dataclasses for plan steps, evidence, and result alignment
│  ├─ llm_client.py               # Ollama text LLM client (plan parsing, keyword extraction)
│  ├─ vision_client.py            # Ollama vision client (clip/frame description)
│  ├─ log_parser.py               # Planner log → structured plan steps via LLM
│  ├─ video_analyzer.py           # Video segmentation, frame sampling, clip labeling
│  └─ alignment_engine.py         # Aligns plan steps to labeled clips; computes deviations
├─ analysis_artifacts/            # Output directory for runs (clips + summaries)
└─ supportingLogs ...             # Example artifacts (if present)
```

## Tech Used and Why
- Streamlit: Rapid, portable UI to upload artifacts and visualize results; zero boilerplate server.
- Python (dataclasses, concurrent futures): Clear modeling of plan/evidence and simple concurrency.
- OpenCV: Robust video I/O and frame access;
- Ollama + LLMs:
  - Llama 3.1 (text): Reliable for parsing semi-structured logs and extracting step keywords.
  - Llama 3.2 Vision (or Llava): Generates short action phrases for frames/clips; critical for visual alignment.

This stack balances accuracy (vision LLMs for action semantics), performance (clip segmentation + sparse frame sampling), and portability (local Ollama, Streamlit UI).

## Installation
1) Python deps
```bash
pip install -r requirements.txt
```

2) Ollama and models
- Install Ollama: https://ollama.com
- Start service: `ollama serve`
- Pull models:
```bash
ollama pull llama3.1
ollama pull llama3.2-vision
```

## Configuration
Edit `configs/config.py` to tweak:
- OLLAMA_BASE_URL (default `http://localhost:11434`)
- LLM_TEXT_MODEL, LLM_TEXT_TEMPERATURE
- VISION_MODEL, VISION_TEMPERATURE
- CLIP_LENGTH_SECONDS (default 5.0)
- FRAME_SAMPLES_PER_CLIP (default 5)

Prompt templates live in `configs/prompt.py` if you need to adjust phrasing.

## Running the Agent
From the repository root:
```bash
PYTHONPATH="$(pwd)" streamlit run main.py
```

## Usage
1) Open the Streamlit UI in your browser.
2) Optionally update Ollama base URL and model names.
3) Upload:
   - `agent_inner_logs.json`
   - One or more videos (`.webm`/`.mp4`)
   - (Optional) Final test output (XML/HTML)
4) Click “Run Analysis”.
5) Review:
   - Per-step alignment 
   - Summary table (Description | Result | Notes)
   - Deviations sections
6) Artifacts:
   - Clips are saved under `analysis_artifacts/<run_id>/clips_segmented/...`

## Notes on Behavior
- The system segments videos into fixed-length clips and samples 4–5 evenly spaced frames per clip.
- Each sampled frame is described by the vision model with reference to the planned actions.
- The final label for a clip is derived from the last sampled frame (contextual refinement across frames).
- Steps are matched to labeled clips via LLM-derived keywords; deviations are flagged if no evidence is found.

## Video Walkthrough (Placeholder)
Add a link or embed here after recording the demo.

## Final Report (Placeholder)
Summarize findings, deviations, and any performance/accuracy notes from sample runs.


