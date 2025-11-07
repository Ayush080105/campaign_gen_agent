# core/tools/question.py
import json
import re
from typing import Dict, Any, List, Tuple
from core.tools.azure_llm import ask_azure_llm

def _safe_parse_questions(raw: str) -> List[str]:
    """
    Try to extract question(s) from an LLM raw response.
    Prefer extracting a single short question. Fallback to heuristics.
    """
    if not raw:
        return []

    # Remove code fences and trim
    cleaned = re.sub(r"^```[\w]*|```$", "", raw.strip(), flags=re.MULTILINE).strip()

    # If LLM returned JSON-like content, try to parse.
    try:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        json_str = match.group(0) if match else cleaned
        parsed = json.loads(json_str)
        # Accept either {"question":"..."} or {"questions":["..."]} or {"next":"..."}
        for key in ("question", "next", "questions"):
            if key in parsed:
                val = parsed[key]
                if isinstance(val, list):
                    return [str(v).strip() for v in val if v]
                return [str(val).strip()]
    except Exception:
        pass

    # Otherwise, split into sentences and pick the likely first question
    # Find question sentences (ending with '?')
    q_sentences = re.findall(r"([A-Z0-9][^?!.]{0,200}\?)", cleaned)
    if q_sentences:
        # Clean and return first question
        return [q_sentences[0].strip()]

    # As fallback: return the whole cleaned text truncated
    return [cleaned.split("\n")[0].strip()][:1]


def ask_campaign_questions(
    history: List[Dict[str, Any]],
    latest_user_message: str = "",
    top_item: str = "",
    max_rounds: int = 4
) -> Dict[str, Any]:
    """
    Generate the next clarifying question (only one) for a campaign chat flow.

    Args:
      history: list of chat events, each is {"role":"assistant" or "user", "content": "..."}
      latest_user_message: the latest user input (can be the initial prompt or answer)
      top_item: optionally pass inferred top item (from sales/eda)
      max_rounds: after this many assistant questions, assistant can mark done=True

    Returns:
      {
        "question": "Next short question string",
        "done": False or True
      }
    """

    # Build context strings
    assistant_qs = [m["content"] for m in history if m.get("role") == "assistant"]
    user_msgs = [m["content"] for m in history if m.get("role") == "user"]
    # include latest user message explicitly (frontend may duplicate in history; safe to include)
    if latest_user_message and (not user_msgs or user_msgs[-1] != latest_user_message):
        user_msgs.append(latest_user_message)

    rounds_done = len(assistant_qs)
    done = rounds_done >= max_rounds  # conservative

    focus_text = f"Focus product (if any): {top_item}" if top_item else "No specific product focus provided."

    # If we think we already have enough answers, flag done (frontend may still send structured answers)
    if done:
        # optional "done" signal; the frontend can now post structured answers to /chat to generate campaign
        return {"question": "I have enough details to create the campaign. Send me the answers as a structured payload to generate the campaign.", "done": True}

    # Compose LLM prompt for next question only
    # Keep instructions concise so LLM returns a single short question.
    prompt = f"""
You are a concise restaurant marketing assistant. You will ask exactly ONE short clarifying question (no preamble, no numbering)
that helps create a WhatsApp marketing campaign. The question should be specific, actionable, and follow-up on what is missing
given the conversation so far.

Context:
- {focus_text}

Chat history (most recent last):
{chr(10).join([f"{'Assistant' if m.get('role')=='assistant' else 'User'}: {m.get('content')}" for m in history])}

Latest user message:
{latest_user_message}

Constraints:
- Return only the question text (a single sentence ending with '?').
- Keep it under 120 characters.
- Prefer to clarify offer, discount, audience, schedule, or image needs.

Return plain text only.
"""

    raw = ask_azure_llm(prompt, temperature=0.35, max_tokens=150) or ""
    next_qs = _safe_parse_questions(raw)

    if not next_qs:
        # fallback bank of questions prioritized by rounds
        fallback_bank = [
            "What is the main goal of this campaign (e.g., increase orders, awareness, or promote a new dish)?",
            "Who is the target audience (e.g., regulars, new customers, students, office workers)?",
            "What offer or discount do you want to run (e.g., 20% off, buy 1 get 1)?",
            "Which dishes or menu items should be highlighted in the message?",
            "Do you want an image with the message? If yes, describe the visual style (cozy, bright, modern).",
            "When would you like to send this campaign (day/time)?",
        ]
        # pick based on how many assistant questions so far
        idx = min(len(assistant_qs), len(fallback_bank) - 1)
        return {"question": fallback_bank[idx], "done": False}

    # pick first parsed question, ensure trimming & final '?'
    q = next_qs[0].strip()
    if not q.endswith("?"):
        q = q.rstrip(".") + "?"
    # guard: length limit
    if len(q) > 180:
        q = q[:177].rstrip() + "?"

    return {"question": q, "done": False}
