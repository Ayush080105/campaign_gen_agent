import re, json

def clean_json_response(raw_response: str):
    clean_response = re.sub(r"^```json|```$", "", raw_response.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(clean_response)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", clean_response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except:
                return {"error": "Invalid JSON", "raw": clean_response}
        return {"error": "No JSON", "raw": clean_response}
