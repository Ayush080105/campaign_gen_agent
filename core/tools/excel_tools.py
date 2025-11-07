import io
import json
import logging
import pandas as pd
from openai import AzureOpenAI

logger = logging.getLogger("ExcelAgent")

# Initialize inside app.py to avoid duplicate connections
client: AzureOpenAI = None  

# ---------------- Excel Utilities ----------------
def load_excel_sheets(excel_bytes: bytes):
    try:
        xls = pd.ExcelFile(io.BytesIO(excel_bytes))
        sheets = {name: xls.parse(name) for name in xls.sheet_names}
        logger.info(f"✅ Loaded Excel sheets: {list(sheets.keys())}")
        return sheets
    except Exception as e:
        logger.error(f"❌ Error loading Excel: {e}")
        return {}

def get_excel_schema(sheets):
    schema = {}
    for name, df in sheets.items():
        schema[name] = [{"name": col, "type": str(df[col].dtype)} for col in df.columns]
    return schema

def format_schema(schema):
    lines = []
    for sheet, cols in schema.items():
        lines.append(f"Sheet: {sheet}")
        for c in cols:
            lines.append(f"  - {c['name']} ({c['type']})")
        lines.append("")
    return "\n".join(lines)

# ---------------- Time Column Handling ----------------
def ensure_datetime_columns(df):
    datetime_cols = []
    for col in df.columns:
        if any(k in col.lower() for k in ["time", "date", "timestamp", "datetime"]):
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.isna().all():
                    parsed = pd.to_datetime(df[col].astype(str), format="%H:%M:%S", errors="coerce")
                if not parsed.isna().all():
                    df[col] = parsed
                    datetime_cols.append(col)
            except Exception:
                continue
    if datetime_cols:
        logger.info(f"🕓 Converted datetime columns: {datetime_cols}")
    return df

# ---------------- Query Generation ----------------
def generate_excel_query(nl_query, schema, azure_client: AzureOpenAI, model_name: str):
    schema_str = format_schema(schema)
    prompt = f"""
You are a data analyst expert in restaurant analytics.
Generate a single valid pandas expression in JSON to answer the user's question.
Use the schema to pick the correct sheet and columns.

Schema:
{schema_str}


Rules:
- Always return JSON like this:
  {{
    "sheet": "name_of_sheet",
    "query": "pandas expression returning a DataFrame or Series"
  }}
- Use df only to refer to any sheet.
- Use `assign()` for datetime parsing:
  df.assign(order_time=pd.to_datetime(df['order_time'], errors='coerce'))
- Never use prose or explanations.

User question: "{nl_query}"
"""

    try:
        response = azure_client.chat.completions.create(
            model=model_name,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}]
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        logger.error(f"❌ Query generation failed: {e}")
        return {"sheet": "", "query": ""}

# ---------------- Query Execution ----------------
def execute_excel_query(sheets, query_code: str):
    try:
        # 🧾 Pick the first non-empty sheet
        df = next((d for d in sheets.values() if not d.empty), None)
        if df is None:
            raise ValueError("No valid data found in the uploaded Excel file.")

        # 🕓 Parse datetime columns if needed
        df = ensure_datetime_columns(df)

        # 🧠 Precompute month/year for datetime columns to handle .dt usage
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[f"{col}_month"] = df[col].dt.month
                df[f"{col}_year"] = df[col].dt.year

        # 🧹 Clean up common typos and handle .dt replacements
        query_code = (
            query_code.replace("grooupby", "groupby")
                      .replace("dataframe", "DataFrame")
                      .replace(".dt.month", "_month")  # temporary mark
                      .replace(".dt.year", "_year")    # temporary mark
                      .replace(".locc", ".loc")
                      .strip()
        )

        # 🧠 Fix invalid syntax: df['col']_month → df['col_month']
        import re
        query_code = re.sub(r"df\[['\"](\w+)['\"]\]_month", r"df['\1_month']", query_code)
        query_code = re.sub(r"df\[['\"](\w+)['\"]\]_year", r"df['\1_year']", query_code)

        # 🛡️ Safe environment — no builtins
        safe_globals = {
            "__builtins__": {},
            "pd": pd,
            "np": __import__("numpy"),
        }
        safe_locals = {"df": df.copy()}

        logger.info(f"⚙️ Executing Excel query: {query_code}")
        exec(f"result = {query_code}", safe_globals, safe_locals)
        result = safe_locals["result"]

        if result is None:
            raise ValueError("Query execution returned None. Please verify the query and data.")

        # ✅ Normalize result for JSON (and avoid misleading "result" wrapper)
        if isinstance(result, pd.DataFrame):
            result = result.head().to_dict(orient="records")

        elif isinstance(result, pd.Series):
            result = result.head().to_dict()

        elif isinstance(result, (list, dict)):
            # already serializable, return as-is
            pass

        elif isinstance(result, (int, float, str)):
            # Return directly as scalar (not wrapped inside {"result": ...})
            result = str(result)

        else:
            # Catch-all: make string, but never wrap in {"result": ...}
            result = str(result)

        logger.info("✅ Excel query executed successfully.")
        return result

    except Exception as e:
        logger.error(f"❌ Query execution error: {e}")
        return None

