import os
from typing import List, Optional, Dict, Any

from .models import PlanStep, ActionEvidence, AlignmentItem, EvaluationResult
from .llm_client import OllamaClient
from .video_analyzer import label_videos_into_clips
from .vision_client import OllamaVisionClient
from configs import config as app_config


def _keywords_for_step(step: PlanStep, ollama: OllamaClient) -> List[str]:
	if step.claimed_action:
		return ollama.derive_action_keywords(step.claimed_action)
	return ollama.derive_action_keywords(step.description)


def align_plan_with_videos(
	plan_steps: List[PlanStep],
	video_paths: List[str],
	output_dir: str,
	max_workers: int = 4,
	ollama: Optional[OllamaClient] = None,
) -> EvaluationResult:
	os.makedirs(output_dir, exist_ok=True)
	ollama_client = ollama or OllamaClient()
	vision_client = OllamaVisionClient(base_url=ollama_client.base_url)

	# 1) Segment videos into clips and label each clip using the final-frame description
	labeled_clips = label_videos_into_clips(
		video_paths=video_paths,
		out_root=os.path.join(output_dir, "clips_segmented"),
		clip_duration_s=app_config.CLIP_LENGTH_SECONDS,
		vision_client=vision_client,
		plan_context=[p.description for p in plan_steps],
		num_samples=app_config.FRAME_SAMPLES_PER_CLIP,
	)

	alignments: List[AlignmentItem] = []
	claimed_but_not_in_video: List[AlignmentItem] = []
	performed_in_video_but_not_in_logs: List[ActionEvidence] = []

	# 2) For each plan step, derive keywords and attempt to match against clip labels
	for step in plan_steps:
		keywords = _keywords_for_step(step, ollama_client)
		kw_u = [k.upper() for k in keywords if k.strip()]
		match_clip: Optional[Dict[str, Any]] = None
		match_kw: Optional[str] = None
		for clip in labeled_clips:
			label = (clip.get("label") or "").upper()
			for k in kw_u:
				if k and k in label:
					match_clip = clip
					match_kw = k
					break
			if match_clip:
				break
		if match_clip:
			ev = ActionEvidence(
				step_index=step.index,
				action_keywords=keywords,
				found_in_video=True,
				first_detected_ts=float(match_clip.get("start") or 0.0),
				clip_path=str(match_clip.get("clip_path") or ""),
				notes=str(match_clip.get("label") or ""),
				text_hits=[(float(match_clip.get("start") or 0.0), match_kw or str(match_clip.get("label") or ""))],
			)
		else:
			ev = ActionEvidence(
				step_index=step.index,
				action_keywords=keywords,
				found_in_video=False,
			)
		align = AlignmentItem(step=step, video=ev)
		alignments.append(align)
		if (step.claimed_status or "").upper().startswith("COMPLETED") and not ev.found_in_video:
			claimed_but_not_in_video.append(align)

	# Identify steps not taken in logs (FAILED/Verification failed)
	not_taken_in_logs: List[PlanStep] = []
	for step in plan_steps:
		status = (step.claimed_status or "").upper()
		if any(bad in status for bad in ["FAILED", "VERIFICATION_FAILED", "CANNOT", "TERMINATE"]) or (
			status and not status.startswith("COMPLETED")
		):
			not_taken_in_logs.append(step)

	# Detect "performed in video but not in logs": if we found evidence for a step with missing/empty claimed_action
	for a in alignments:
		if a.video.found_in_video and not a.step.claimed_action:
			performed_in_video_but_not_in_logs.append(a.video)

	return EvaluationResult(
		plan_steps=plan_steps,
		alignments=alignments,
		not_taken_in_logs=not_taken_in_logs,
		claimed_but_not_in_video=claimed_but_not_in_video,
		performed_in_video_but_not_in_logs=performed_in_video_but_not_in_logs,
	)


