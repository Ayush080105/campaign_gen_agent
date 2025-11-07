import os
from datetime import datetime, timedelta
from azure.storage.blob import BlobServiceClient, BlobSasPermissions, generate_blob_sas
from core.config import AZURE_CONNECTION_STRING,AZURE_CONTAINER_NAME 

# ----------------- CONFIG -----------------
blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
container_client = blob_service_client.get_container_client(AZURE_CONTAINER_NAME)

os.makedirs("output", exist_ok=True)


def upload_to_azure_blob(local_file_path: str, blob_name: str) -> str:
    """
    Upload a local file to Azure Blob Storage and return a signed URL (valid for 24h).
    """
    # Upload file
    blob_client = container_client.get_blob_client(blob_name)
    with open(local_file_path, "rb") as data:
        blob_client.upload_blob(data, overwrite=True)

    # Generate SAS (valid for 24 hours)
    sas_token = generate_blob_sas(
        account_name=blob_service_client.account_name,
        container_name=AZURE_CONTAINER_NAME,
        blob_name=blob_name,
        account_key=blob_service_client.credential.account_key,
        permission=BlobSasPermissions(read=True),
        expiry=datetime.utcnow() + timedelta(hours=24),
    )

    # Construct the signed URL
    signed_url = f"{blob_client.url}?{sas_token}"

    print(f"✅ Uploaded to Azure: {blob_client.url}")
    print(f"🔗 Downloadable URL (valid 24h): {signed_url}")
    return signed_url
