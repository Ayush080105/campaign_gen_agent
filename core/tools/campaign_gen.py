import os, base64, logging
from datetime import datetime
from core.tools.azure_llm import ask_azure_llm
from core.tools.json_utils import clean_json_response
from core.tools.image_gen import generate_image_with_gemini
from core.tools.azure_blob import upload_to_azure_blob  # ✅ Import uploader

logger = logging.getLogger("CampaignGen")


def generate_response(menu_text, user_input, history, top_item=None):
    formatted_history = "\n".join(f"{m['role']}: {m['content']}" for m in history)

    prompt = f"""
You are a marketing strategist. Generate a WhatsApp campaign based on:
Menu: {menu_text[:1500]}
User Message: {user_input}
Top Item: {top_item}
History: {formatted_history}

Return JSON:
{{
  "campaign_title": "string",
  "whatsapp_message_template": "string",
  "best_send_time": "string",
  "image_prompt": "string"
}}
"""

    raw = ask_azure_llm(prompt, temperature=0.7, max_tokens=800)
    data = clean_json_response(raw)

    # Synchronously generate image if image_prompt exists
    if data.get("image_prompt"):
        try:
            # 🧠 Step 1: Generate image locally
            local_path = generate_image_with_gemini(data["image_prompt"])

            if os.path.exists(local_path):
                # 🗂️ Step 2: Upload to Azure Blob
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                blob_name = f"campaign_images/campaign_{timestamp}.png"
                image_url = upload_to_azure_blob(local_path, blob_name)

                # ✅ Step 3: Attach both base64 + Azure URL
                with open(local_path, "rb") as f:
                    data["image_base64"] = base64.b64encode(f.read()).decode()

                data["image_url"] = image_url
                logger.info(f"🖼️ Image uploaded to Azure: {image_url}")

                # (Optional) Clean up local file
                os.remove(local_path)

        except Exception as e:
            logger.warning(f"⚠️ Image generation/upload failed: {e}")
            data["image_base64"] = None
            data["image_url"] = None

    return data


