from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple


@dataclass
class PlanStep:
	"""One intended step from the planner log."""
	index: int
	description: str
	expected_outcome: Optional[str] = None
	claimed_action: Optional[str] = None
	claimed_status: Optional[str] = None  # COMPLETED_SUCCESSFULLY, FAILED, etc.
	claimed_details: Optional[str] = None


@dataclass
class ActionEvidence:
	"""Video evidence of an action."""
	step_index: int
	action_keywords: List[str]
	found_in_video: bool
	first_detected_ts: Optional[float] = None
	clip_path: Optional[str] = None
	notes: Optional[str] = None
	text_hits: List[Tuple[float, str]] = field(default_factory=list)  # list of (timestamp, matched_text)


@dataclass
class AlignmentItem:
	"""Alignment outcome for one step/action."""
	step: PlanStep
	video: ActionEvidence


@dataclass
class EvaluationResult:
	"""Final JSON response structure."""
	plan_steps: List[PlanStep]
	alignments: List[AlignmentItem]
	not_taken_in_logs: List[PlanStep]  # steps planned but explicitly marked not taken/failed in logs
	claimed_but_not_in_video: List[AlignmentItem]  # steps claimed taken but no video evidence
	performed_in_video_but_not_in_logs: List[ActionEvidence]  # if any detected events not in logs

	def to_jsonable(self) -> Dict[str, Any]:
		def plan_to_dict(p: PlanStep) -> Dict[str, Any]:
			return {
				"index": p.index,
				"description": p.description,
				"expected_outcome": p.expected_outcome,
				"claimed_action": p.claimed_action,
				"claimed_status": p.claimed_status,
				"claimed_details": p.claimed_details,
			}

		def evidence_to_dict(e: ActionEvidence) -> Dict[str, Any]:
			return {
				"step_index": e.step_index,
				"action_keywords": e.action_keywords,
				"found_in_video": e.found_in_video,
				"first_detected_ts": e.first_detected_ts,
				"clip_path": e.clip_path,
				"notes": e.notes,
				"text_hits": [{"timestamp": t, "matched_text": m} for (t, m) in e.text_hits],
			}

		def alignment_to_dict(a: AlignmentItem) -> Dict[str, Any]:
			return {
				"step": plan_to_dict(a.step),
				"video": evidence_to_dict(a.video),
			}

		return {
			"plan_steps": [plan_to_dict(p) for p in self.plan_steps],
			"alignments": [alignment_to_dict(a) for a in self.alignments],
			"not_taken_in_logs": [plan_to_dict(p) for p in self.not_taken_in_logs],
			"claimed_but_not_in_video": [alignment_to_dict(a) for a in self.claimed_but_not_in_video],
			"performed_in_video_but_not_in_logs": [evidence_to_dict(e) for e in self.performed_in_video_but_not_in_logs],
		}


