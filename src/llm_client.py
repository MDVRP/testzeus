import json
from typing import Dict, Any, List, Optional
import requests
from configs import config as app_config
from configs import prompt as app_prompt


class OllamaClient:
	def __init__(self, base_url: str = app_config.OLLAMA_BASE_URL, model: str = app_config.LLM_TEXT_MODEL):
		self.base_url = base_url.rstrip("/")
		self.model = model

	def is_available(self) -> bool:
		try:
			resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
			return resp.status_code == 200
		except Exception:
			return False

	def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
		payload = {
			"model": self.model,
			"messages": [
				{"role": "system", "content": system_prompt},
				{"role": "user", "content": user_prompt},
			],
			"stream": False,
			"options": {"temperature": temperature},
		}
		resp = requests.post(f"{self.base_url}/api/chat", json=payload)
		resp.raise_for_status()
		data = resp.json()
		return data.get("message", {}).get("content", "")

	def extract_json(self, text: str) -> Optional[Dict[str, Any]]:
		"""Attempt to extract the first JSON object from a text chunk."""
		start = text.find("{")
		end = text.rfind("}")
		if start == -1 or end == -1 or end <= start:
			return None
		try:
			return json.loads(text[start : end + 1])
		except Exception:
			return None

	def derive_action_keywords(self, step_description: str) -> List[str]:
		sys = app_prompt.text_keywords_system_prompt()
		user = f"Action: {step_description}"
		raw = self.chat(sys, user, temperature=app_config.LLM_TEXT_TEMPERATURE)
		data = self.extract_json(raw)
		if not data or "keywords" not in data or not isinstance(data["keywords"], list):
			# Fallback heuristic keywords
			return [w.strip() for w in step_description.split()[:6]]
		return [str(k).strip() for k in data["keywords"] if str(k).strip()]


