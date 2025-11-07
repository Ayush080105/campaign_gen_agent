import os
import base64
import time
import logging
from typing import Dict, List
import google.generativeai as genai
from google.generativeai import GenerativeModel
from ..config import GEMINI_MODEL, GOOGLE_API_KEY

logger = logging.getLogger(__name__)

# -------------------- Gemini Configuration --------------------
genai.configure(api_key=GOOGLE_API_KEY)

OUTPUT_DIR = os.path.join(os.getcwd(), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save_image_local(file_name: str, image_bytes: bytes) -> str:
    """Save image bytes to local disk and return file path."""
    file_path = os.path.join(OUTPUT_DIR, f"{file_name}.png")
    with open(file_path, "wb") as f:
        f.write(image_bytes)
    return file_path


class RegenerateTool:
    """Tool for regenerating or editing an image using Gemini without OCR."""

    @staticmethod
    def run(
        prompt: str,
        image_bytes: bytes,
        retries: int = 2
    ) -> Dict:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if not image_bytes:
            raise ValueError("Image data is required.")

        model_name = GEMINI_MODEL or "gemini-2.0-flash-image"
        model = GenerativeModel(model_name)

        # ------------------ Create improved instruction ------------------
        system_instruction = (
            "You are a professional visual prompt engineer and brand designer."
        )

        user_instruction = (
            f'User Original Prompt (must remain first, verbatim): "{prompt}"\n\n'
            "Now expand and rewrite this prompt into a highly detailed, visually rich brief for AI image generation.\n"
            "Include design guidance, composition, colors, typography, and branding hints.\n\n"
            "Guidelines:\n"
            "1. Preserve the original wording at the very start.\n"
            "2. Expand it into a visually descriptive design brief.\n"
            "3. Suggest layout, style, color palette, lighting, and textures.\n"
            "4. Include logo/branding subtly if available.\n"
            "5. End with: 'high-quality, photorealistic, sharp, clean'."
        )

        edit_instruction = f"{system_instruction}\n\n{user_instruction}"
        logger.info(f"🔹 Gemini edit instruction:\n{edit_instruction}")

        inputs = [
            {"role": "user", "parts": [{"text": edit_instruction}, {"mime_type": "image/png", "data": image_bytes}]}
        ]

        last_error = None
        for attempt in range(1, retries + 1):
            try:
                result = model.generate_content(
                    inputs,
                    generation_config={"response_modalities": ["IMAGE"]}
                )

                variations: List[Dict] = []
                for idx, cand in enumerate(result.candidates):
                    for part in cand.content.parts:
                        if getattr(part, "inline_data", None) and getattr(part.inline_data, "data", None):
                            out_bytes = part.inline_data.data
                            local_path = _save_image_local(f"regen_{idx+1}", out_bytes)
                            img_b64 = base64.b64encode(out_bytes).decode("utf-8")

                            variations.append({
                                "path": local_path,
                                "base64": img_b64
                            })

                if variations:
                    return {
                        "prompt_used": prompt,
                        "variations": variations
                    }

                logger.warning(f"⚠️ Gemini returned no variations on attempt {attempt}")

            except Exception as e:
                last_error = e
                logger.warning(f"⚠️ Image regeneration failed (attempt {attempt}): {e}")
                time.sleep(1)

        raise RuntimeError(f"Gemini regeneration failed after {retries} attempts: {last_error}")
