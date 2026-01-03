import json
import os
import tempfile
import shutil
from datetime import datetime
from typing import List, Optional

import streamlit as st

from src.llm_client import OllamaClient
from src.log_parser import parse_planner_log_with_llm
from src.alignment_engine import align_plan_with_videos
from configs import config as app_config


st.set_page_config(page_title="Hercules Run Analysis Agent", layout="wide")


def save_uploaded_file(upload, out_dir: str) -> str:
	os.makedirs(out_dir, exist_ok=True)
	path = os.path.join(out_dir, upload.name)
	with open(path, "wb") as f:
		f.write(upload.getbuffer())
	return path


def main():
	st.title("Hercules Test Run – Analysis Agent")
	st.caption("Validates that the planned steps were actually executed and visible in video evidence.")

	with st.expander("Ollama Configuration", expanded=False):
		base_url = st.text_input("Ollama Base URL", value=app_config.OLLAMA_BASE_URL)
		model = st.text_input("Text Model", value=app_config.LLM_TEXT_MODEL)
		vision_model = st.text_input("Vision Model", value=app_config.VISION_MODEL)

	st.markdown("### Upload Inputs")
	uploaded_logs = st.file_uploader("agent_inner_logs.json", type=["json"], accept_multiple_files=False)
	uploaded_videos = st.file_uploader("Video recordings (webm/mp4)", type=["webm", "mp4"], accept_multiple_files=True)
	uploaded_result = st.file_uploader("Final test output (XML/HTML) [optional]", type=["xml", "html", "htm"], accept_multiple_files=False)

	run_btn = st.button("Run Analysis", type="primary")

	if run_btn:
		if not uploaded_logs or not uploaded_videos:
			st.error("Please upload both planner logs and at least one video.")
			st.stop()
		with st.status("Preparing...", expanded=False) as status:
			# Prepare input/output locations
			repo_root = os.path.dirname(os.path.abspath(__file__))
			run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
			# Inputs can remain temp; clips will be stored inside repo under output_dir
			tmp_root = tempfile.mkdtemp(prefix="analysis_agent_")
			input_dir = os.path.join(tmp_root, "inputs")
			os.makedirs(input_dir, exist_ok=True)
			log_path = save_uploaded_file(uploaded_logs, input_dir)
			video_paths: List[str] = []
			for v in uploaded_videos:
				video_paths.append(save_uploaded_file(v, input_dir))
			result_path: Optional[str] = None
			if uploaded_result:
				result_path = save_uploaded_file(uploaded_result, input_dir)
			# Output directory inside the repository (clips will be saved here)
			output_dir = os.path.join(repo_root, "analysis_artifacts", run_id)
			os.makedirs(output_dir, exist_ok=True)
			status.update(label="Parsing planner logs with Llama 3.1 (Ollama)...", state="running")

		ollama = OllamaClient(base_url=base_url, model=model)
		if not ollama.is_available():
			st.warning("Could not reach Ollama at the configured URL. Ensure `ollama serve` is running and the model is pulled.")

		# Load log json
		with open(log_path, "r", encoding="utf-8") as f:
			log_data = json.load(f)
		plan_steps = parse_planner_log_with_llm(log_data, ollama)

		st.success(f"Parsed {len(plan_steps)} steps from planner logs.")
		with st.expander("Planned Steps", expanded=False):
			for p in plan_steps:
				st.write(f"{p.index}. {p.description}")
				if p.claimed_action:
					st.caption(f"Claimed: {p.claimed_action}")
				if p.claimed_status:
					st.caption(f"Status: {p.claimed_status}")

		st.info("Analyzing video(s) for visible evidence. This can take a few minutes depending on length and OCR speed.")
		result = align_plan_with_videos(
			plan_steps=plan_steps,
			video_paths=video_paths,
			output_dir=output_dir,
			max_workers=min(4, max(1, os.cpu_count() or 2)),
			ollama=ollama,
		)
		# st.markdown("### Alignment Results")
		# # Show per-step outcomes
		# for a in result.alignments:
		# 	with st.container(border=True):
		# 		st.write(f"Step {a.step.index}: {a.step.description}")
		# 		if a.step.claimed_action:
		# 			st.caption(f"Claimed: {a.step.claimed_action}")
		# 		if a.step.claimed_status:
		# 			st.caption(f"Log Status: {a.step.claimed_status}")
		# 		if a.video.found_in_video:
		# 			st.success(f"Evidence found at ~{a.video.first_detected_ts:.2f}s")
		# 			if a.video.clip_path and os.path.exists(a.video.clip_path):
		# 				with open(a.video.clip_path, "rb") as vf:
		# 					st.video(vf.read())
		# 		else:
		# 			st.warning("No visible evidence detected in the video for this action.")

		# Build concise summary table: Description | Result | Notes
		def _fmt_ts(ts: Optional[float]) -> str:
			if ts is None:
				return ""
			secs = int(round(ts))
			mm = secs // 60
			ss = secs % 60
			return f"{mm:02d}:{ss:02d}"

		# Aggregate per-step across videos
		step_to_rows = {}
		for a in result.alignments:
			key = a.step.index
			row = step_to_rows.get(key, {
				"description": a.step.description,
				"observed": False,
				"first_ts": None,
				"note": "",
				"claimed_completed": (a.step.claimed_status or "").upper().startswith("COMPLETED"),
			})
			if a.video.found_in_video:
				row["observed"] = True
				# Keep earliest timestamp
				if row["first_ts"] is None or (a.video.first_detected_ts is not None and a.video.first_detected_ts < row["first_ts"]):
					row["first_ts"] = a.video.first_detected_ts
					# Prefer first matched keyword if available
					note_kw = a.video.text_hits[0][1] if a.video.text_hits else ""
					if note_kw:
						row["note"] = f"Matched '{note_kw}' at {_fmt_ts(a.video.first_detected_ts)}"
					else:
						row["note"] = f"Observed at {_fmt_ts(a.video.first_detected_ts)}"
			step_to_rows[key] = row

		# Form rows for display
		display_rows = []
		any_deviation = False
		for idx in sorted(step_to_rows.keys()):
			row = step_to_rows[idx]
			if row["observed"]:
				result_str = "✅ Observed"
				notes_str = row["note"] or "-"
			else:
				# Deviation only if it was claimed completed; otherwise mark as deviation with generic note
				result_str = "❌ Deviation"
				any_deviation = True
				if row["claimed_completed"]:
					notes_str = "Step skipped in video"
				else:
					notes_str = "No visible evidence"
			display_rows.append({
				"Description": row["description"],
				"Result": result_str,
				"Notes": notes_str,
			})

		st.markdown("### Summary")
		st.table(display_rows)
		if not any_deviation:
			st.write("➡ No deviations detected.")

		# JSON output removed per request; results shown in tables and sections only.

		# Highlight deviations
		st.markdown("### Deviations")
		if result.not_taken_in_logs:
			st.error("Actions not taken according to logs:")
			for s in result.not_taken_in_logs:
				st.write(f"- {s.index}. {s.description} (Status: {s.claimed_status})")
		else:
			st.success("No actions marked as not taken in logs.")

		if result.claimed_but_not_in_video:
			st.error("Actions claimed in logs but not visible in video:")
			for a in result.claimed_but_not_in_video:
				st.write(f"- {a.step.index}. {a.step.description}")
		else:
			st.success("No claimed actions missing from video evidence.")

		# Per request: do not display "Actions visible in video but not claimed in logs (heuristic)"

		# Cleanup: remove analysis_artifacts for this run after analysis is done
		try:
			if os.path.isdir(output_dir):
				shutil.rmtree(output_dir)
			parent_dir = os.path.dirname(output_dir)
			if os.path.isdir(parent_dir) and not os.listdir(parent_dir):
				os.rmdir(parent_dir)
		except Exception:
			pass

if __name__ == "__main__":
	main()


