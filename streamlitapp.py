import streamlit as st
import requests
import uuid
import json

# =====================================================
# CONFIG
# =====================================================
BACKEND_URL = "http://127.0.0.1:8000/chat"  # Change this if deployed
REGENERATE_URL = "http://127.0.0.1:8000/regenerate_image"

st.set_page_config(page_title="🍕 Restaurant Campaign Agent", page_icon="🍕", layout="wide")
st.title("🍕 Restaurant Campaign Agent")

# =====================================================
# SESSION INIT
# =====================================================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []
if "menu_pdf" not in st.session_state:
    st.session_state.menu_pdf = None
if "orders_excel" not in st.session_state:
    st.session_state.orders_excel = None

account_id = "demo_user"

# =====================================================
# SIDEBAR — File Uploads
# =====================================================
st.sidebar.header("📂 Upload Data Files")
menu_pdf = st.sidebar.file_uploader("Upload Menu PDF", type=["pdf"])
orders_excel = st.sidebar.file_uploader("Upload Orders Excel", type=["xlsx", "xls", "csv"])

if menu_pdf:
    st.session_state.menu_pdf = menu_pdf
if orders_excel:
    st.session_state.orders_excel = orders_excel

st.sidebar.info("Tip: Upload both menu and order data for best campaign insights!")

# =====================================================
# CHAT INTERFACE
# =====================================================
chat_container = st.container()
user_message = st.chat_input("Type your message...")

# --- Helper to display previous chat messages ---
def render_chat():
    for msg in st.session_state.history:
        role = msg["role"]
        if role == "user":
            st.chat_message("user").markdown(msg["content"])
        else:
            st.chat_message("assistant").markdown(msg["content"])

render_chat()

# =====================================================
# ON USER MESSAGE
# =====================================================
if user_message:
    st.session_state.history.append({"role": "user", "content": user_message})

    with st.spinner("Thinking..."):
        files = {}
        data = {
            "message": user_message,
            "history": json.dumps(st.session_state.history),
            "session_id": st.session_state.session_id,
            "account_id": account_id,
        }

        if st.session_state.menu_pdf:
            files["menu_pdf"] = (
                st.session_state.menu_pdf.name,
                st.session_state.menu_pdf,
                "application/pdf"
            )

        if st.session_state.orders_excel:
            files["orders_excel"] = (
                st.session_state.orders_excel.name,
                st.session_state.orders_excel,
                "application/vnd.ms-excel"
            )

        try:
            response = requests.post(BACKEND_URL, data=data, files=files)
            if response.status_code == 200:
                result = response.json()

                # ===========================================================
                # 🏷️ Handle Campaign Generation Output
                # ===========================================================
                if "campaign_title" in result:
                    bot_reply = f"""
### 🏷️ {result['campaign_title']}

**📅 Best Send Time:** {result.get('best_send_time', 'N/A')}

**💬 WhatsApp Message Template:**
> {result.get('whatsapp_message_template', '')}

**🎨 Image Prompt:** {result.get('image_prompt', '')}
"""

                    st.chat_message("assistant").markdown(bot_reply)

                    # --- Render campaign image if available ---
                    image_shown = False

                    # 1️⃣ Prefer showing from Azure Blob URL
                    if "image_url" in result and result["image_url"]:
                        try:
                            with st.chat_message("assistant"):
                                st.image(
                                    result["image_url"],
                                    caption="🖼️ Azure-hosted Campaign Image (24h valid link)",
                                    use_container_width=True
                                )

                            # ✅ Place markdown outside chat_message to allow HTML rendering
                            st.markdown(
                                f'<a href="{result["image_url"]}" download="campaign_image.png" '
                                f'style="text-decoration:none;font-weight:bold;">📥 Download Campaign Image</a>',
                                unsafe_allow_html=True
                            )
                            image_shown = True
                        except Exception as e:
                            st.warning(f"⚠️ Could not render image from Azure: {e}")

                    # 2️⃣ Fallback to base64 (local)
                    if not image_shown and "image_base64" in result and result["image_base64"]:
                        try:
                            st.chat_message("assistant").image(
                                f"data:image/png;base64,{result['image_base64']}",
                                caption="🖼️ Generated Campaign Image (local base64 fallback)",
                                use_container_width=True
                            )
                            image_shown = True
                        except Exception as e:
                            st.warning(f"⚠️ Could not render image: {e}")

                    st.session_state.history.append({
                        "role": "assistant",
                        "content": bot_reply
                    })

                # ===========================================================
                # 🤖 Handle Question or Step in Campaign Flow
                # ===========================================================
                elif "question" in result:
                    bot_reply = f"**{result['question']}**"
                    st.chat_message("assistant").markdown(bot_reply)
                    st.session_state.history.append({"role": "assistant", "content": bot_reply})

                # ===========================================================
                # 📊 Handle Knowledge Query Result
                # ===========================================================
                elif "excel_result" in result:
                    pretty = json.dumps(result["excel_result"], indent=2, ensure_ascii=False)
                    bot_reply = f"📊 **Result:**\n```\n{pretty}\n```"
                    st.chat_message("assistant").markdown(bot_reply)
                    st.session_state.history.append({"role": "assistant", "content": bot_reply})

                # ===========================================================
                # 🧠 Handle Direct Answer or Fallback
                # ===========================================================
                elif "answer" in result:
                    bot_reply = result["answer"]
                    st.chat_message("assistant").markdown(bot_reply)
                    st.session_state.history.append({"role": "assistant", "content": bot_reply})

                else:
                    st.chat_message("assistant").markdown(str(result))
                    st.session_state.history.append({"role": "assistant", "content": str(result)})

            else:
                st.chat_message("assistant").markdown(f"❌ Backend error: {response.text}")

        except Exception as e:
            st.chat_message("assistant").markdown(f"⚠️ Connection error: {e}")

    st.rerun()

# =====================================================
# BONUS FEATURE: Regenerate Campaign Image
# =====================================================
st.sidebar.subheader("🎨 Regenerate Campaign Image")
prompt = st.sidebar.text_input("Prompt for image regeneration:")
uploaded_image = st.sidebar.file_uploader("Upload existing image", type=["png", "jpg", "jpeg"])

if st.sidebar.button("Regenerate Image") and prompt and uploaded_image:
    with st.spinner("Generating new image variations..."):
        files = {"image": (uploaded_image.name, uploaded_image, "image/png")}
        data = {"prompt": prompt}

        try:
            resp = requests.post(REGENERATE_URL, data=data, files=files)
            if resp.status_code == 200:
                res = resp.json()
                st.sidebar.success("✅ Image regenerated successfully!")
                for i, img_b64 in enumerate(res["images_base64"], start=1):
                    st.sidebar.image(
                        f"data:image/png;base64,{img_b64}",
                        caption=f"Variation {i}",
                        use_container_width=True
                    )
            else:
                st.sidebar.error(f"❌ Error: {resp.text}")
        except Exception as e:
            st.sidebar.error(f"⚠️ Failed: {e}")
