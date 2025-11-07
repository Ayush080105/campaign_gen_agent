from openai import AzureOpenAI
from core.config import AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, API_VERSION, AZURE_DEPLOYMENT_NAME
import logging

logger = logging.getLogger("AzureLLM")

client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
)

def ask_azure_llm(prompt, temperature=0.7, max_tokens=800):
    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are a professional restaurant marketing strategist."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"❌ Azure LLM error: {e}")
        return f"Error from Azure LLM: {str(e)}"
