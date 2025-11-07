import os
import yaml


CONFIG_PATH = os.path.join(os.getcwd(), "config.yaml")

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

GOOGLE_API_KEY = config["gemini"]["api_key"]
GEMINI_MODEL = config["gemini"]["model"]


AZURE_OPENAI_ENDPOINT = config["azure"]["gpt_endpoint"]
AZURE_OPENAI_API_KEY = config["azure"]["gpt_key"]
AZURE_DEPLOYMENT_NAME= config["azure"]["deployment_name"]
API_VERSION= config["azure"]["api_version"]

AZURE_CONNECTION_STRING= config["azure"]["connection_string"]
AZURE_CONTAINER_NAME= config["azure"]["container_name"]
