# Central configuration for models and analysis parameters

# Ollama base URL
OLLAMA_BASE_URL = "http://localhost:11434"

# Text LLM (planner/log parsing, keywords)
LLM_TEXT_MODEL = "llama3.1"
LLM_TEXT_TEMPERATURE = 0.1

# Vision model (image-to-text for clip/frame descriptions)
VISION_MODEL = "llama3.2-vision"
VISION_TEMPERATURE = 0.1

# Video processing
CLIP_LENGTH_SECONDS = 15.0
FRAME_SAMPLES_PER_CLIP = 5


