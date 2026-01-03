import json
from typing import List, Dict, Any
from .models import PlanStep
from .llm_client import OllamaClient
from configs import prompt as app_prompt


def parse_planner_log_with_llm(log_data: Dict[str, Any], ollama: OllamaClient) -> List[PlanStep]:
	"""
	Parse the planner agent's chat log to extract planned steps and claimed actions/outcomes.
	Returns a list of PlanStep objects in intended order.
	"""
	messages = log_data.get("planner_agent", [])
	# Build a condensed text for the LLM
	linear_text: List[str] = []
	for msg in messages:
		role = msg.get("role") or msg.get("name") or "unknown"
		content = msg.get("content")
		if isinstance(content, dict):
			linear_text.append(f"{role.upper()}: {json.dumps(content)}")
		else:
			linear_text.append(f"{role.upper()}: {content}")
	joined = "\n".join(linear_text)

	system_prompt = app_prompt.text_plan_parse_system_prompt()
	user_prompt = (
		"Extract the structured steps as requested from this log:\n\n"
		f"{joined}\n\n"
		"Respond as compact JSON like: {\"steps\": [{\"index\":1, \"description\":\"...\", \"claimed_action\":\"...\", \"claimed_status\":\"...\", \"claimed_details\":\"...\"}, ...]}"
	)
	raw = ollama.chat(system_prompt, user_prompt, temperature=0.1)
	data = ollama.extract_json(raw) or {}
	steps_json = data.get("steps", [])
	print(f"Steps JSON: {steps_json}")
	plan_steps: List[PlanStep] = []
	for s in steps_json:
		try:
			plan_steps.append(
				PlanStep(
					index=int(s.get("index")),
					description=str(s.get("description") or "").strip(),
					claimed_action=(str(s.get("claimed_action")).strip() if s.get("claimed_action") else None),
					claimed_status=(str(s.get("claimed_status")).strip() if s.get("claimed_status") else None),
					claimed_details=(str(s.get("claimed_details")).strip() if s.get("claimed_details") else None),
				)
			)
		except Exception:
			continue
	# Fallback if LLM failed: derive naive steps from the last assistant plan
	print(f"Plan steps: {plan_steps}")
	return sorted(plan_steps, key=lambda p: p.index)


