import base64
import io
from typing import Optional, Union

import numpy as np
import requests
from PIL import Image
from configs import config as app_config
from configs import prompt as app_prompt


class OllamaVisionClient:
	def __init__(self, base_url: str = app_config.OLLAMA_BASE_URL, model: str = app_config.VISION_MODEL):
		self.base_url = base_url.rstrip("/")
		self.model = model

	def is_available(self) -> bool:
		try:
			resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
			return resp.status_code == 200
		except Exception:
			return False

	def _encode_image_b64(self, image: Union[Image.Image, np.ndarray]) -> str:
		if isinstance(image, np.ndarray):
			# Assume RGB or BGR; convert to RGB
			arr = image
			if arr.ndim == 3 and arr.shape[2] == 3:
				# Heuristic: treat as RGB if likely already RGB; caller should convert if needed
				img = Image.fromarray(arr)
			else:
				img = Image.fromarray(arr)
		else:
			img = image
		buf = io.BytesIO()
		img.save(buf, format="JPEG", quality=85)
		return base64.b64encode(buf.getvalue()).decode("utf-8")

	def describe_image_action(self, image: Union[Image.Image, np.ndarray], instruction: Optional[str] = None, temperature: float = 0.1) -> str:
		"""
		Calls a vision-capable model (e.g., llava) to produce a short phrase describing
		the visible UI action in the image.
		"""
		url = f"{self.base_url}/api/chat"
		prompt = app_prompt.vision_single_frame_system_prompt() + " " + f"Specific Instruction: {instruction or 'Describe the action.'}"
		combined_prompt = prompt
		img_b64 = self._encode_image_b64(image)
		payload = {
			"model": self.model,
			"messages": [
				{"role": "user", "content": combined_prompt, "images": [img_b64]}
			],
			"stream": False,
			"options": {"temperature": temperature},
		}
		resp = requests.post(f"{self.base_url}/api/chat", json=payload)
		resp.raise_for_status()
		data = resp.json()
		return data.get("message", {}).get("content", "") or ""

	def describe_image_action_with_context(self, image: Union[Image.Image, np.ndarray], previous_label: Optional[str], instruction: Optional[str] = None, temperature: float = 0.1) -> str:
		"""
		Given the previous frame's action hypothesis, refine or keep the short action phrase
		for the current frame. If no change is needed, you may return the previous label.
		"""
		prev = previous_label or ""
		sys_prompt = app_prompt.vision_context_system_prompt()
		if prev:
			user_prompt = f"Previous action: {prev}\nReference plan: {instruction or ''}\nUpdate the action for this frame in 3-6 words (or keep the same if still accurate)."
		else:
			user_prompt = f"Describe the visible UI action in 3-6 words.\nReference plan: {instruction or ''}"
		img_b64 = self._encode_image_b64(image)
		payload = {
			"model": self.model,
			"messages": [
				{"role": "system", "content": sys_prompt},
				{"role": "user", "content": user_prompt, "images": [img_b64]},
			],
			"stream": False,
			"options": {"temperature": temperature},
		}
		resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=300)
		resp.raise_for_status()
		data = resp.json()
		return data.get("message", {}).get("content", "") or ""


