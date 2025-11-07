import os
import base64
from datetime import datetime
import google.generativeai as genai
from google.generativeai import GenerativeModel
from core.config import GOOGLE_API_KEY
from core.tools.azure_blob import upload_to_azure_blob  
import logging

logging.basicConfig(
     level=logging.INFO,
     format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("CampaignAgent")


def generate_image_with_gemini(prompt: str) -> str:
    """
    Generate an image using Gemini and upload it to Azure Blob Storage.
    Returns the 24-hour signed Azure Blob URL.
    """
    logger.info(f"🖼️ Generating image via Gemini: {prompt[:100]}...")

    try:
        # ✅ Configure Gemini API key
        genai.configure(api_key=GOOGLE_API_KEY)

        # Initialize model
        model = GenerativeModel("gemini-2.5-flash-image-preview")

        # Generate image
        result = model.generate_content(
            [prompt],
            generation_config={"response_modalities": ["IMAGE"]}
        )

        # Extract and save image
        for candidate in result.candidates:
            for part in candidate.content.parts:
                if hasattr(part, "inline_data") and part.inline_data and part.inline_data.data:
                    img_data = part.inline_data.data

                    # 🗂️ Save locally
                    os.makedirs("output", exist_ok=True)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    file_path = f"output/gemini_image_{timestamp}.png"

                    with open(file_path, "wb") as f:
                        f.write(img_data)

                    logger.info(f"✅ Image saved locally at: {file_path}")

                    # ✅ Upload to Azure Blob
                    blob_name = f"gemini_images/gemini_image_{timestamp}.png"
                    signed_url = upload_to_azure_blob(file_path, blob_name)

                    logger.info(f"🔗 Image uploaded to Azure: {signed_url}")
                    return signed_url  # Return Azure signed URL directly

        return "Error: No image generated."

    except Exception as e:
        logger.error(f"❌ Gemini generation failed: {e}")
        return f"Error generating image: {str(e)}"
