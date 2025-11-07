import json
import io
import time
import logging
import pandas as pd
import numpy as np
from datetime import datetime, date
from typing import Any, Dict
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import AzureOpenAI
from starlette.requests import Request
from starlette.responses import Response
from starlette.middleware.base import BaseHTTPMiddleware

# --- Local Imports ---
from core.tools.pdf_utils import extract_text_from_pdf
from core.tools.excel_tools import (
    load_excel_sheets,
    get_excel_schema,
    execute_excel_query,
    generate_excel_query,
)
from core.tools.campaign_gen import generate_response
from core.tools.azure_llm import ask_azure_llm
from core.tools.question import ask_campaign_questions
from core.tools.regenerate_tool import RegenerateTool
from core.config import (
    AZURE_DEPLOYMENT_NAME,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
)

# ===========================================================
# Logging & App Setup
# ===========================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("CampaignAgent")

class LargeUploadMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request._body = await request.body()
        if len(request._body) > 100 * 1024 * 1024:
            return Response("Request too large", status_code=413)
        return await call_next(request)

app = FastAPI(title="Restaurant Campaign Agent", version="5.4")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
app.add_middleware(LargeUploadMiddleware)

# ===========================================================
# Azure OpenAI Client
# ===========================================================
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2024-06-01",
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

# ===========================================================
# Session Store (per session_id)
# ===========================================================
SESSION_STORE: Dict[str, Dict[str, Any]] = {}
SESSION_TIMEOUT = 30 * 60  # 30 minutes

def clean_expired_sessions():
    now = time.time()
    expired = [sid for sid, s in SESSION_STORE.items() if now - s.get("last_access", 0) > SESSION_TIMEOUT]
    for sid in expired:
        SESSION_STORE.pop(sid, None)
        logger.info(f"🧹 Session expired and cleared: {sid}")

def get_or_create_session(session_id: str):
    clean_expired_sessions()
    if session_id not in SESSION_STORE:
        SESSION_STORE[session_id] = {
            "top_item": None,
            "menu_text": None,
            "eda_summary": None,
            "excel_context": None,
            "in_qna": False,
            "last_access": time.time(),
        }
    else:
        SESSION_STORE[session_id]["last_access"] = time.time()
    return SESSION_STORE[session_id]

# ===========================================================
# Helpers
# ===========================================================
def classify_preferred_source(message: str, azure_client, model_name: str) -> Dict[str, bool]:
    """
    Use LLM to decide whether the message should use the menu (PDF) or Excel (analytics) source.
    """
    try:
        prompt = f"""
You are an intent classifier for a restaurant assistant.

Given a user message, classify which data source should be preferred:

1. "Menu" — if the user asks about ingredients, prices, menu items, calories, food details, or similar.
2. "Excel" — if the user asks about sales, orders, revenue, quantities, top/least sold items, analytics, or performance.
3. "None" — if neither applies.

Return STRICT JSON:
{{ "menu_pref": true/false, "excel_pref": true/false, "reasoning": "short explanation" }}

User message:
"{message}"
"""

        response = azure_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Classify message intent for menu vs Excel preference."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=150,
        )

        raw = response.choices[0].message.content
        result = safe_extract_json(raw)
        return {
            "menu_pref": bool(result.get("menu_pref", False)),
            "excel_pref": bool(result.get("excel_pref", False)),
            "reasoning": result.get("reasoning", "No reasoning returned.")
        }

    except Exception as e:
        logger.warning(f"⚠️ classify_preferred_source failed: {e}")
        return {"menu_pref": False, "excel_pref": False, "reasoning": "Fallback (LLM failed)."}
    
    
def safe_extract_json(text: str) -> Dict[str, Any]:
    if not text or "{" not in text:
        return {}
    try:
        start, end = text.find("{"), text.rfind("}")
        return json.loads(text[start:end + 1])
    except Exception:
        try:
            return json.loads(text.strip())
        except Exception:
            return {}

def df_to_serializable(obj):
    """Convert pandas DataFrame, Series, or datetime-like to JSON-serializable structure."""
    try:
        import pandas as pd
        # --- Handle DataFrame ---
        if isinstance(obj, pd.DataFrame):
            obj = obj.copy()
            # Convert datetime columns to string
            for col in obj.columns:
                if pd.api.types.is_datetime64_any_dtype(obj[col]):
                    obj[col] = obj[col].astype(str)
            # Reset index if it’s non-trivial (like groupby results)
            if obj.index.names != [None]:
                obj = obj.reset_index()
            return obj.to_dict(orient="records")

        # --- Handle Pandas Series ---
        elif isinstance(obj, pd.Series):
            if pd.api.types.is_datetime64_any_dtype(obj):
                obj = obj.astype(str)
            return obj.to_dict()

        # --- Handle Numpy objects ---
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()

        # --- Handle single timestamps ---
        elif isinstance(obj, (pd.Timestamp, np.datetime64, datetime, date)):
            return str(obj)

        # --- Handle dicts and lists recursively ---
        elif isinstance(obj, dict):
            return {k: df_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [df_to_serializable(item) for item in obj]

        # --- Handle JSON-safe types ---
        elif isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj

        # --- Fallback: try string conversion ---
        return str(obj)
    except Exception as e:
        logger.warning(f"⚠️ df_to_serializable failed: {e}")
        return {"error": "unserializable_result", "raw_type": str(type(obj))}


def safe_ask_campaign_questions(**kwargs):
    """Call ask_campaign_questions safely regardless of signature."""
    try:
        return ask_campaign_questions(**kwargs)
    except TypeError:
        try:
            return ask_campaign_questions(
                kwargs.get("latest_user_message", ""), kwargs.get("top_item", "")
            )
        except Exception as e:
            logger.warning(f"⚠️ Question generation fallback failed: {e}")
            return {"question": "What would you like to promote?", "done": False}


# ===========================================================
# /chat Endpoint (Session-aware, Fixed)
# ===========================================================
@app.post("/chat")
async def restaurant_campaign(
    background_tasks: BackgroundTasks,
    menu_pdf: UploadFile = File(None),
    orders_excel: UploadFile = File(None),
    message: str = Form(""),
    history: str = Form("[]"),
    session_id: str = Form(...),
    account_id: str = Form(...),
):
    try:
        logger.info(f"🚀 /chat request — session={session_id}, account={account_id}")

        # --- Parse history safely ---
        try:
            history_data = json.loads(history) if history else []
        except Exception:
            history_data = []
            logger.warning("⚠️ Invalid history JSON; using empty list.")

        # --- Load or create session ---
        session = get_or_create_session(session_id)

        # --- Load uploaded files (Excel & Menu) ---
        pdf_bytes = await menu_pdf.read() if menu_pdf else None
        excel_bytes = await orders_excel.read() if orders_excel else None

        # ===========================================================
        # 🧠 FAST-PATH — User just gave final campaign answer
        # ===========================================================
        if session.get("awaiting_final_campaign_answer"):
            logger.info("⚡ Detected final campaign answer — skipping intent and generating campaign.")
            session["awaiting_final_campaign_answer"] = False  # reset flag
            session["in_qna"] = False  # reset Q&A flag

            # Collect all Q&A from history
            answers = []
            for i in range(len(history_data)):
                if (
                    history_data[i].get("role") == "assistant"
                    and i + 1 < len(history_data)
                    and history_data[i + 1].get("role") == "user"
                ):
                    answers.append({
                        "question": history_data[i]["content"],
                        "answer": history_data[i + 1]["content"],
                    })

            response = generate_response(
                menu_text=session.get("menu_text", ""),
                user_input=json.dumps(answers, ensure_ascii=False),
                history=history_data,
                top_item=session.get("top_item", "Top Item"),
            )
            response.update({"session_id": session_id, "account_id": account_id})

            # Clear session after campaign generation to end session
            SESSION_STORE.pop(session_id, None)
            logger.info(f"🧹 Session cleared after campaign generation: {session_id}")

            return JSONResponse(response)

        # ===========================================================
        # 🧩 PRECHECK — Structured Campaign Answers (Skip Intent)
        # ===========================================================
        try:
            parsed_candidate = json.loads(message)
            is_answers_payload = (
                isinstance(parsed_candidate, list)
                and all(isinstance(x, dict) and "question" in x and "answer" in x for x in parsed_candidate)
            )
            parsed_answers = parsed_candidate if is_answers_payload else None
        except Exception:
            is_answers_payload, parsed_answers = False, None

        if is_answers_payload:
            logger.info("🧠 Detected structured Q&A payload — skipping intent classification.")
            response = generate_response(
                menu_text=session.get("menu_text", ""),
                user_input=json.dumps(parsed_answers, ensure_ascii=False),
                history=history_data,
                top_item=session.get("top_item", "Top Item"),
            )
            response.update({"session_id": session_id, "account_id": account_id})
            return JSONResponse(response)

        # ===========================================================
        # 🧩 SKIP INTENT IF IN Q&A MODE
        # ===========================================================
        if session.get("in_qna") and not session.get("awaiting_final_campaign_answer"):
            logger.info("🔄 In Q&A mode — skipping intent detection and jumping to campaign flow.")
            intent_name = "Campaign"
        else:
            # ===========================================================
            # Step 0: Intent Detection
            # ===========================================================
            intent_prompt = f"""
You are a JSON classifier for a restaurant assistant.

User message: "{message}"

Determine the intent:
1. "Campaign" — user wants marketing/promo content (offers, milestones, celebrations).
2. "KnowledgeQuery" — user wants facts, analytics, or data insights.

Return JSON:
{{ "intent": "Campaign" or "KnowledgeQuery", "reasoning": "short explanation" }}
"""
            try:
                intent_decision = ask_azure_llm(intent_prompt, temperature=0.1, max_tokens=150)
                intent_result = safe_extract_json(intent_decision)
            except Exception as e:
                logger.warning(f"⚠️ Intent classification failed: {e}")
                intent_result = {}

            intent_name = str(intent_result.get("intent", "KnowledgeQuery"))
            logger.info(f"🎯 Intent detected: {intent_result}")



        # ===========================================================
        # Decide preferred source (menu PDF vs Excel)
        # ===========================================================
        # 🧠 Use LLM to classify preferred data source
        source_class = classify_preferred_source(message, azure_client=client, model_name=AZURE_DEPLOYMENT_NAME)
        menu_pref = source_class["menu_pref"] and pdf_bytes is not None
        excel_pref = source_class["excel_pref"] and excel_bytes is not None

        logger.info(f"🔎 LLM Source Classification — menu_pref={menu_pref}, excel_pref={excel_pref} | Reason: {source_class['reasoning']}")


        # ===========================================================
        # CAMPAIGN FLOW
        # ===========================================================
        if intent_name.lower().startswith("campaign"):
            logger.info("🎨 Campaign flow initiated.")
            session["in_qna"] = True  # Set Q&A mode

            # Parse JSON again for structured Q&A payloads (if any)
            try:
                parsed_candidate = json.loads(message)
                is_answers_payload = (
                    isinstance(parsed_candidate, list)
                    and all(isinstance(x, dict) and "question" in x and "answer" in x for x in parsed_candidate)
                )
                parsed_answers = parsed_candidate if is_answers_payload else None
            except Exception:
                is_answers_payload, parsed_answers = False, None

            if is_answers_payload or message.strip().startswith("[{"):
                logger.info("🧠 Structured answers detected — forcing campaign generation.")
                response = generate_response(
                    menu_text=session.get("menu_text", ""),
                    user_input=json.dumps(parsed_answers or message, ensure_ascii=False),
                    history=history_data,
                    top_item=session.get("top_item", "Top Item"),
                )
                response.update({"session_id": session_id, "account_id": account_id})
                return JSONResponse(response)

            # --- Prepare Excel summary once per session ---
            if session.get("excel_context") is None:
                if excel_bytes:
                    try:
                        sheets = load_excel_sheets(excel_bytes)
                        logger.info(f"✅ Loaded Excel sheets: {list(sheets.keys())}")
                        if sheets:
                            schema = get_excel_schema(sheets)
                            qj = generate_excel_query(
                                nl_query=message,
                                schema=schema,
                                azure_client=client,
                                model_name=AZURE_DEPLOYMENT_NAME,
                            )
                            qj = safe_extract_json(qj) if isinstance(qj, str) else (qj or {})
                            query_text = (qj.get("query") or "").strip() or \
                                         "df.groupby('pizza_name')['quantity'].sum().sort_values(ascending=False).head(5)"
                            raw = execute_excel_query(sheets, query_text)
                            serializable = df_to_serializable(raw)
                            serializable = serializable if serializable is not None else []
                            session["excel_context"] = serializable
                            session["eda_summary"] = str(serializable)[:800]
                            # Infer top item
                            if isinstance(serializable, list) and serializable:
                                first = serializable[0]
                                if isinstance(first, dict):
                                    session["top_item"] = (
                                        first.get("pizza_name")
                                        or first.get("item")
                                        or first.get("name")
                                        or first.get("product")
                                        or first.get("result")
                                        or "Top Item"
                                    )
                                else:
                                    session["top_item"] = str(first)
                            elif isinstance(serializable, dict) and serializable:
                                session["top_item"] = next(iter(serializable.keys()), "Top Item")
                            else:
                                session["top_item"] = "Top Item"
                    except Exception as e:
                        logger.error(f"❌ Excel handling failed: {e}")
                        session["excel_context"], session["top_item"] = [], "Top Item"
                else:
                    session["excel_context"] = []
                    session["top_item"] = session.get("top_item") or "Top Item"

            # --- Cache menu text if missing ---
            if not session.get("menu_text") and pdf_bytes:
                try:
                    session["menu_text"] = extract_text_from_pdf(io.BytesIO(pdf_bytes))
                    logger.info("✅ Menu text extracted.")
                except Exception as e:
                    logger.warning(f"⚠️ Menu PDF extraction failed: {e}")

            # --- Ask next campaign question ---
            logger.info(f"🏷️ Top Item Inferred: {session.get('top_item')}")
            next_q = safe_ask_campaign_questions(
                history=history_data,
                latest_user_message=message,
                top_item=session.get("top_item", "Top Item"),
            )
            question_text = next_q.get("question", "What would you like to promote?")
            done_flag = bool(next_q.get("done", False))

            if done_flag:
                # Instead of generating immediately, mark waiting state
                session["awaiting_final_campaign_answer"] = True
                logger.info("✅ All questions asked — awaiting user's final short answer.")
                return JSONResponse({
                    "intent": "Campaign",
                    "status": "awaiting_final_answer",
                    "question": "Anything else to add ?",
                    "done": True,
                    "top_item": session.get("top_item"),
                    "session_id": session_id,
                    "account_id": account_id,
                })

            return JSONResponse({
                "intent": "Campaign",
                "status": "awaiting_answer",
                "question": question_text,
                "done": done_flag,
                "top_item": session.get("top_item"),
                "session_id": session_id,
                "account_id": account_id,
            })

        # ===========================================================
        # KnowledgeQuery Flow (LLM-driven, clean and simple)
        # ===========================================================
        else:
            logger.info("🧮 Processing KnowledgeQuery — using LLM source classification.")

            # Get cached or extracted menu text (if any)
            menu_text = session.get("menu_text", "") or ""

            # ------------------------------
            # Excel Query (if LLM says Excel)
            # ------------------------------
            if excel_pref and excel_bytes:
                try:
                    sheets = load_excel_sheets(excel_bytes)
                    if not sheets:
                        raise ValueError("No sheets found in uploaded Excel.")

                    schema = get_excel_schema(sheets)
                    menu_text = session.get("menu_text", "")

                    # --- Generate Excel query safely ---
                    query_json = generate_excel_query(
                        nl_query=message,
                        schema=schema,
                        azure_client=client,
                        model_name=AZURE_DEPLOYMENT_NAME
                    )

                    # Normalize query_json to dict
                    if query_json is None:
                        logger.warning("⚠️ generate_excel_query returned None")
                        query_json = {}
                    elif isinstance(query_json, str):
                        query_json = safe_extract_json(query_json) or {}
                    elif not isinstance(query_json, dict):
                        logger.warning(f"⚠️ Unexpected type from generate_excel_query: {type(query_json)}")
                        query_json = {}

                    query_code = (query_json.get("query") or "").strip()
                    if not query_code:
                        logger.warning(f"⚠️ No valid query found, using fallback query.")
                        query_code = "df.groupby('pizza_name')['quantity'].sum().sort_values(ascending=False).head(5)"

                    # --- Execute Excel query safely ---
                    raw_result = execute_excel_query(sheets, query_code)
                    if raw_result is None:
                        logger.warning("⚠️ execute_excel_query returned None, returning empty result.")
                        serializable = []
                    else:
                        serializable = df_to_serializable(raw_result) or []

                    logger.info("✅ Excel analytics result generated successfully.")
                    return JSONResponse({
                        "intent": "KnowledgeQuery",
                        "query_type": "SalesAnalytics",
                        "excel_result": serializable,
                        "executed_query": query_code
                    })

                except Exception as e:
                    logger.exception("❌ Excel query handling failed:")
                    return JSONResponse({
                        "intent": "KnowledgeQuery",
                        "query_type": "SalesAnalyticsError",
                        "error": str(e)
                    })

            # ------------------------------
            # Menu Query (if LLM says Menu)
            # ------------------------------
            elif menu_pref and pdf_bytes:
                try:
                    # Extract and clean menu text
                    if not menu_text:
                        raw_text = extract_text_from_pdf(io.BytesIO(pdf_bytes))
                        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                        structured_lines = []
                        import re
                        for i, line in enumerate(lines):
                            if re.search(r"(\$|₹|€)\s*\d", line) and i > 0:
                                structured_lines[-1] = f"{structured_lines[-1]} — {line}"
                            else:
                                structured_lines.append(line)
                        menu_text = "\n".join(structured_lines)
                        session["menu_text"] = menu_text
                        logger.info(f"✅ Menu structured and cached (len={len(menu_text)}).")

                    # Ask the LLM a direct menu-based question
                    qa_prompt = f"""
        You are a restaurant assistant with access to this menu:

        --- MENU START ---
        {menu_text[:6000]}
        --- MENU END ---

        User question: "{message}"

        If the question is about price or items, use the text above to answer.
        If the user asks for the costliest or cheapest item, compare prices.
        If unsure, say "I'm not sure based on the current menu."
        """
                    llm_response = ask_azure_llm(qa_prompt, temperature=0.1, max_tokens=400)
                    answer = llm_response.strip()

                    logger.info(f"🍽️ Menu answer: {answer[:150]}")
                    return JSONResponse({
                        "intent": "KnowledgeQuery",
                        "query_type": "MenuInfo",
                        "answer": answer,
                        "menu_text_preview": menu_text[:500]
                    })

                except Exception as e:
                    logger.warning(f"⚠️ Menu handling failed: {e}")
                    return JSONResponse({
                        "intent": "KnowledgeQuery",
                        "query_type": "MenuError",
                        "error": str(e)
                    })

            # ------------------------------
            # Fallback if neither source
            # ------------------------------
            else:
                logger.info("⚠️ No data source matched — using LLM fallback.")
                fallback_prompt = f"""
        User asked: "{message}"
        No Excel or menu file is available. Reply briefly based on general restaurant knowledge.
        """
                try:
                    resp = ask_azure_llm(fallback_prompt, temperature=0.2, max_tokens=200)
                    return JSONResponse({
                        "intent": "KnowledgeQuery",
                        "query_type": "LLMFallback",
                        "answer": resp.strip()
                    })
                except Exception as e:
                    return JSONResponse({
                        "intent": "KnowledgeQuery",
                        "query_type": "Error",
                        "error": str(e)
                    })

    except Exception as exc:
        logger.exception("❌ Error during /chat execution:")
        return JSONResponse({"error": str(exc), "intent": "Error"}, status_code=500)
    
# ===========================================================
# Image Regeneration
# ===========================================================
@app.post("/regenerate_image")
async def regenerate_image(prompt: str = Form(...), image: UploadFile = None):
    try:
        image_bytes = await image.read() if image else None
        if not image_bytes:
            raise HTTPException(status_code=400, detail="No image uploaded.")
        regen_result = RegenerateTool.run(prompt=prompt, image_bytes=image_bytes)
        images_base64 = [v["base64"] for v in regen_result.get("variations", [])]
        return {"prompt_used": prompt, "images_base64": images_base64}
    except Exception as e:
        logger.exception("❌ Error during image regeneration.")
        raise HTTPException(status_code=500, detail=str(e))

# ===========================================================
# Health Check
# ===========================================================
@app.get("/")
def home():
    return {"message": "🍕 Restaurant Campaign Agent API — dynamic, multi-session, and production-ready!"}
