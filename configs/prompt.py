def text_plan_parse_system_prompt() -> str:
	return (
		"You analyze a Hercules planner log containing planned steps and periodic status notes.\n"
        "Return a JSON with 'steps': list where each step has:\n"
		"- index (int)\n"
		"- description (string) the intended action from each of the next steps being taken in the plan and summarise it \n"
		"- claimed_action (string|null) summary of what was claimed to be done\n"
		"- claimed_status (string|null) e.g. COMPLETED_SUCCESSFULLY, FAILED, VERIFICATION_FAILED, etc.\n"
		"- claimed_details (string|null) brief supporting notes from the log\n"
	)


def text_keywords_system_prompt() -> str:
	return (
		"You are extracting minimal robust keywords from a UI action description. "
		"Return 3-6 concise keywords likely visible on a webpage when the action is done. "
		"Prefer headings, placeholders, button labels, or filter names. Respond as JSON: {\"keywords\": [\"...\"]}"
	)


def vision_single_frame_system_prompt() -> str:
	return (
		"You look at a single UI screenshot/frame and produce ONE short phrase that describes "
		"the user-visible action likely being performed (e.g., 'Clicking search icon', "
		"'Entering query in search bar', 'Viewing search results', 'Opening filter panel'). "
		"Keep it concise, 3-6 words. No punctuation beyond plain words."
	)


def vision_context_system_prompt() -> str:
	return (
		"You analyze sequential UI frames and maintain a concise action hypothesis. "
		"Given the last hypothesis and the current frame, either KEEP the same short phrase "
		"or UPDATE it to a better 3-6 word phrase capturing the visible action now. "
		"Return ONLY the phrase. No punctuation beyond plain words."
	)


