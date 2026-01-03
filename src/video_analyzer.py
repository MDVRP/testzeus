import os
import re
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
from PIL import Image
from .vision_client import OllamaVisionClient


def _describe_frame_action(frame_bgr: np.ndarray, vision_client: OllamaVisionClient, previous_label: Optional[str] = None, instruction: Optional[str] = None) -> str:
	"""
	Use a vision LLM (e.g., Llava via Ollama) to generate a short phrase
	describing the visible UI action in the frame.
	"""
	# Convert BGR to RGB for PIL
	frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
	img = Image.fromarray(frame_rgb)
	try:
		if previous_label:
			desc = vision_client.describe_image_action_with_context(img, previous_label=previous_label, instruction=instruction) or ""
		else:
			desc = vision_client.describe_image_action(img, instruction=instruction)
	except Exception:
		desc = ""
	# Uppercase for keyword matching consistency
	return re.sub(r"\s+", " ", desc).strip().upper()


 


def _file_nonempty(path: str) -> bool:
	return bool(path) and os.path.exists(path) and max(1, os.path.getsize(path)) > 1


def _opencv_extract_clip(video_path: str, out_path: str, start_s: float, end_s: float) -> str:
	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		return ""
	fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
	width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
	height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
	if width <= 0 or height <= 0:
		cap.release()
		return ""
	start_frame = max(0, int(round(start_s * fps)))
	end_frame = max(start_frame, int(round(end_s * fps)))
	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
	if not writer.isOpened():
		cap.release()
		return ""
	cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
	frame_idx = start_frame
	while frame_idx <= end_frame:
		ret, frame = cap.read()
		if not ret:
			break
		writer.write(frame)
		frame_idx += 1
	writer.release()
	cap.release()
	return out_path if _file_nonempty(out_path) else ""


def extract_clip_range(video_path: str, out_dir: str, start_s: float, end_s: float, label: Optional[str] = None) -> str:
	"""
	Extract a clip between start_s and end_s using OpenCV writer only.
	"""
	os.makedirs(out_dir, exist_ok=True)
	start = max(0.0, start_s)
	dur = max(0.01, end_s - start_s)
	lbl = re.sub(r"[^A-Za-z0-9_\-]+", "_", label or "clip")
	out_path = os.path.join(out_dir, f"{lbl}_{int(round(start*1000))}_{int(round((start+dur)*1000))}_cv2.mp4")
	return _opencv_extract_clip(video_path, out_path, start, start + dur)

def analyze_video_for_action(video_path: str, keywords: List[str], tmp_dir: str, sample_fps: float = 1.0, vision_client: Optional[OllamaVisionClient] = None) -> Dict[str, Optional[object]]:
	"""
	Sample video, describe frames with a vision LLM, and search for keywords.
	Returns dict with 'found' (bool), 'first_ts' (float|None), 'clip_path' (str|None), 'text_hits' (list).
	"""
	vc = vision_client or OllamaVisionClient()
	samples = _sample_video_frames(video_path, sample_fps=sample_fps)
	hits = _find_text_hits(samples, keywords, vc)
	if not hits:
		return {"found": False, "first_ts": None, "clip_path": None, "text_hits": []}
	first_ts = hits[0][0]
	clip = extract_clip(video_path, tmp_dir, first_ts, label="evidence")
	return {"found": True, "first_ts": first_ts, "clip_path": clip, "text_hits": hits}


def get_video_duration(video_path: str) -> float:
	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		return 0.0
	fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
	total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
	cap.release()
	if fps <= 0.0:
		return 0.0
	return total_frames / fps


def segment_video_to_clips(video_path: str, out_dir: str, clip_duration_s: float = 5.0) -> List[Dict[str, object]]:
	"""
	Split the whole video into fixed-duration clips and return metadata.
	"""
	os.makedirs(out_dir, exist_ok=True)
	total_dur = get_video_duration(video_path)
	if total_dur <= 0.0:
		return []
	segments: List[Dict[str, object]] = []
	start = 0.0
	idx = 0
	while start < total_dur:
		end = min(start + clip_duration_s, total_dur)
		path = extract_clip_range(video_path, out_dir, start_s=start, end_s=end, label=f"seg_{idx:04d}")
		end = min(start + clip_duration_s, total_dur)
		segments.append({"index": idx, "start": start, "end": end, "clip_path": path})
		idx += 1
		start += clip_duration_s
	return segments


def label_clip_action(clip_path: str, vision_client: OllamaVisionClient, plan_context: Optional[List[str]] = None, num_samples: int = 5) -> str:
	"""
	Iterate frames of a clip, update action description per frame,
	and return the last non-empty description as the label for the clip.
	"""
	cap = cv2.VideoCapture(clip_path)
	if not cap.isOpened():
		return ""
	fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
	total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
	last_desc = ""
	instruction = None
	if plan_context:
		short = "; ".join([p for p in plan_context][:6])
		instruction = f"Reference plan actions: {short}"
	# Evenly spaced frame indices across the clip
	if total_frames <= 0:
		cap.release()
		return last_desc
	samples = max(1, int(num_samples))
	if samples == 1:
		indices = [0]
	else:
		indices = [int(round(i * (total_frames - 1) / (samples - 1))) for i in range(samples)]
	for frame_idx in indices:
		cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
		ret, frame = cap.read()
		if not ret:
			continue
		desc = _describe_frame_action(frame, vision_client, previous_label=last_desc, instruction=instruction)
		if desc:
			last_desc = desc
	cap.release()
	return last_desc


def label_videos_into_clips(video_paths: List[str], out_root: str, clip_duration_s: float, vision_client: OllamaVisionClient, plan_context: Optional[List[str]] = None, num_samples: int = 5) -> List[Dict[str, object]]:
	"""
	For each video, segment into clips, label each clip using the final frame description,
	and return a list of labeled clips with metadata.
	"""
	all_labeled: List[Dict[str, object]] = []
	for vp in video_paths:
		out_dir = os.path.join(out_root, os.path.splitext(os.path.basename(vp))[0])
		segments = segment_video_to_clips(vp, out_dir, clip_duration_s=clip_duration_s)
		for seg in segments:
			clip_path = str(seg["clip_path"])
			label = label_clip_action(clip_path, vision_client, plan_context=plan_context, num_samples=num_samples)
			all_labeled.append({
				"video_path": vp,
				"clip_path": clip_path,
				"clip_index": int(seg["index"]),
				"start": float(seg["start"]),
				"end": float(seg["end"]),
				"label": label,
			})
	return all_labeled


