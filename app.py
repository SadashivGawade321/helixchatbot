import streamlit as st
import os
import base64
import time
from dotenv import load_dotenv, find_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from groq import Groq

# Load environment variables
load_dotenv(find_dotenv())

# Page config MUST be the first Streamlit command
st.set_page_config(page_title="Helix Medical AI", page_icon="🏥", layout="wide", initial_sidebar_state="expanded")

# =========================
# INIT SESSION STATE
# =========================
if "messages" not in st.session_state: st.session_state.messages = []
if "consent_given" not in st.session_state: st.session_state.consent_given = False
if "questions_asked" not in st.session_state: st.session_state.questions_asked = 0
if "images_analyzed" not in st.session_state: st.session_state.images_analyzed = 0
if "estimated_tokens" not in st.session_state: st.session_state.estimated_tokens = 0

# =========================
# CONSENT GATE
# =========================
@st.dialog("⚖️ Professional Medical Consent")
def consent_dialog():
    st.error("**Important Disclaimer**")
    st.write("I acknowledge that Zap is an AI assistant and not a certified medical professional. The information provided is for educational and informational purposes only. I agree to consult a certified physician before making any medical decisions based on this analysis.")
    if st.button("I Acknowledge and Agree", use_container_width=True, type="primary"):
        st.session_state.consent_given = True
        st.rerun()

if not st.session_state.consent_given:
    consent_dialog()
    st.stop()


# =========================
# STYLES & FLOATING BUTTON
# =========================
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background-color: #0f172a; /* Deep Slate Blue */
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }

    /* Medical Theme Background Orbs (Teal, Cyan, Blue) */
    .bg-orb-1 { position: fixed; top: -10%; left: -10%; width: 40rem; height: 40rem; background-color: rgba(45, 212, 191, 0.08); border-radius: 9999px; filter: blur(128px); animation: pulse 6s infinite; z-index: 0; }
    .bg-orb-2 { position: fixed; bottom: -10%; right: -10%; width: 40rem; height: 40rem; background-color: rgba(56, 189, 248, 0.08); border-radius: 9999px; filter: blur(128px); animation: pulse 6s infinite; animation-delay: 2s; z-index: 0; }

    @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: .5; transform: scale(1.05); } }

    /* Floating Booking Button */
    .floating-btn {
        position: fixed;
        bottom: 90px;
        right: 20px;
        background: linear-gradient(135deg, #0ea5e9, #0284c7);
        color: white !important;
        width: 60px;
        height: 60px;
        border-radius: 50%;
        text-decoration: none !important;
        border-bottom: none !important;
        font-size: 28px;
        box-shadow: 0 10px 25px rgba(14, 165, 233, 0.5);
        z-index: 9999;
        transition: transform 0.2s, box-shadow 0.2s;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    
    /* Neon Popup Tooltip */
    .floating-btn::before {
        content: "Book ur slot at Helix Hospital";
        position: absolute;
        right: 75px;
        background: rgba(15, 23, 42, 0.9);
        color: #38bdf8; /* Neon Cyan */
        border: 1px solid #38bdf8;
        box-shadow: 0 0 10px #38bdf8, 0 0 20px rgba(56, 189, 248, 0.3);
        padding: 10px 15px;
        border-radius: 8px;
        font-size: 14px;
        font-weight: bold;
        font-family: 'Inter', sans-serif;
        white-space: nowrap;
        opacity: 0;
        visibility: hidden;
        transition: all 0.3s cubic-bezier(0.68, -0.55, 0.265, 1.55);
        transform: translateX(15px);
        pointer-events: none;
    }

    .floating-btn:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 15px 30px rgba(14, 165, 233, 0.7);
    }
    
    .floating-btn:hover::before {
        opacity: 1;
        visibility: visible;
        transform: translateX(0);
    }

    .stChatInputContainer { padding-bottom: 30px !important; background-color: transparent !important; border: none !important; }
    .stChatInputContainer > div { background: rgba(255, 255, 255, 0.03) !important; backdrop-filter: blur(16px) !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; border-radius: 1rem !important; color: white !important; }
    .stChatInputContainer textarea { color: rgba(255, 255, 255, 0.9) !important; }
    
    .stChatMessage { background-color: rgba(255, 255, 255, 0.03) !important; backdrop-filter: blur(10px) !important; border: 1px solid rgba(255, 255, 255, 0.05) !important; border-radius: 1rem !important; padding: 1rem !important; margin-bottom: 1rem !important; }
    [data-testid="chatAvatarIcon-user"] { background-color: rgba(255, 255, 255, 0.1) !important; }
    [data-testid="chatAvatarIcon-assistant"] { background-color: #0ea5e9 !important; }

    .main .block-container { max-width: 900px; }
</style>

<!-- Background Orbs & Floating Button -->
<div class="bg-orb-1"></div>
<div class="bg-orb-2"></div>
<a href="https://t.me/Sadashiv1234_bot" target="_blank" class="floating-btn" title="Book Hospital Slot">🏥</a>
""", unsafe_allow_html=True)


# =========================
# SIDEBAR ANALYTICS
# =========================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2966/2966327.png", width=60)
    st.markdown("## Helix Hospital AI")
    st.divider()
    st.markdown("### 📊 Session Analytics")
    st.metric("Questions Asked", st.session_state.questions_asked)
    st.metric("Images Analyzed", st.session_state.images_analyzed)
    st.metric("Est. Tokens Used", f"{st.session_state.estimated_tokens:,}")
    
    st.divider()
    st.markdown("### ⚙️ Settings")
    persona = st.selectbox(
        "🧠 Response Style",
        ["👨‍⚕️ Doctor Mode (Clinical, technical)", "🧑‍🤝‍🧑 Patient Mode (Simple, reassuring)"],
    )

# =========================
# HOSPITAL LANDING PAGE HERO
# =========================
if len(st.session_state.messages) == 0:
    st.markdown("""
    <div style="text-align: center; padding: 40px 0 20px 0;">
        <h1 style="font-size: 3.5rem; font-weight: 800; background: linear-gradient(to right, #38bdf8, #2dd4bf); -webkit-background-clip: text; color: transparent; margin-bottom: 10px;">
            Helix Medical AI
        </h1>
        <p style="font-size: 1.2rem; color: #94a3b8; max-width: 600px; margin: 0 auto 30px auto;">
            Next-generation healthcare intelligence. Upload your X-Rays, ask clinical questions, and get instant medical analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature Cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div style='background: rgba(255,255,255,0.03); padding: 25px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); text-align: center; height: 100%; transition: transform 0.2s;' onmouseover="this.style.transform='translateY(-5px)'" onmouseout="this.style.transform='translateY(0)'">
            <h1 style='font-size: 2.5rem; margin:0; padding:0;'>🔍</h1>
            <h3 style='color: #f8fafc; font-size: 1.2rem; margin-top:10px;'>Instant Analysis</h3>
            <p style='color: #94a3b8; font-size: 0.95rem;'>Upload multiple X-Ray scans for instant AI anomaly detection.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div style='background: rgba(255,255,255,0.03); padding: 25px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); text-align: center; height: 100%; transition: transform 0.2s;' onmouseover="this.style.transform='translateY(-5px)'" onmouseout="this.style.transform='translateY(0)'">
            <h1 style='font-size: 2.5rem; margin:0; padding:0;'>🎙️</h1>
            <h3 style='color: #f8fafc; font-size: 1.2rem; margin-top:10px;'>Voice Enabled</h3>
            <p style='color: #94a3b8; font-size: 0.95rem;'>Hands-free clinical consultation using real-time transcription.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div style='background: rgba(255,255,255,0.03); padding: 25px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); text-align: center; height: 100%; transition: transform 0.2s;' onmouseover="this.style.transform='translateY(-5px)'" onmouseout="this.style.transform='translateY(0)'">
            <h1 style='font-size: 2.5rem; margin:0; padding:0;'>📑</h1>
            <h3 style='color: #f8fafc; font-size: 1.2rem; margin-top:10px;'>Smart RAG</h3>
            <p style='color: #94a3b8; font-size: 0.95rem;'>Get precise answers backed by citations from medical documents.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.write("")
    st.write("")


col_dummy, col_export = st.columns([4, 1])
with col_export:
    if len(st.session_state.messages) > 0:
        chat_history = "\n\n".join([f"**{m['role'].capitalize()}**: {m['content']}" for m in st.session_state.messages])
        st.download_button("📄 Export Report", data=chat_history, file_name="helix_medical_report.md", mime="text/markdown", use_container_width=True)

# =========================
# INITIALIZE RAG COMPONENTS
# =========================
@st.cache_resource
def load_vector_db():
    try:
        DB_FAISS_PATH = "vectorstore/db_faiss"
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
        return db
    except Exception as e:
        return None

db = load_vector_db()

@st.cache_resource
def load_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5, api_key=os.environ.get("GROQ_API_KEY"))

@st.cache_resource
def load_vision_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5)

llm = load_llm()
vision_llm = load_vision_llm()
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

CUSTOM_PROMPT_TEMPLATE = """
You are an expert medical AI Assistant. 
The user has selected the following response style: {persona}.

If the style is "Doctor Mode": Explain using clinical terminology, dense detail, and professional medical jargon.
If the style is "Patient Mode": Explain everything in very simple, reassuring terms without heavy jargon.

Use the context below to answer the question. If you don't know the answer, just say that you don't know.
Always cite your sources using the exact file names provided in the context.
At the very end of your response, ALWAYS provide 3 bullet points labeled "Suggested Follow-ups:" with related questions the user could ask next.

Context:
{context}

Question: {question}

Answer:
"""
prompt_template = PromptTemplate(template=CUSTOM_PROMPT_TEMPLATE, input_variables=["context", "question", "persona"])

def encode_image(uploaded_file):
    return base64.b64encode(uploaded_file.getvalue()).decode('utf-8')

# =========================
# CHAT INTERFACE
# =========================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input(
    "Type a medical question, upload X-Rays, or use the mic...", 
    accept_file=True, 
    file_type=["png", "jpg", "jpeg"],
    accept_audio=True
)

if prompt:
    user_text = prompt.text
    uploaded_files = prompt.get("files", [])
    audio_file = prompt.get("audio", None)
    
    st.session_state.questions_asked += 1
    
    # 🎙️ Process Audio Input
    if audio_file is not None:
        with st.spinner("Transcribing audio..."):
            transcription = groq_client.audio.transcriptions.create(
                file=("audio.wav", audio_file.getvalue()), model="whisper-large-v3-turbo",
            )
            user_text = transcription.text if transcription.text else user_text

    # Display user input
    with st.chat_message("user"):
        if user_text:
            st.markdown(user_text)
            st.session_state.messages.append({"role": "user", "content": user_text})
        
        if uploaded_files:
            cols = st.columns(len(uploaded_files))
            for idx, uf in enumerate(uploaded_files):
                cols[idx].image(uf, width=250, caption=uf.name)
            st.session_state.images_analyzed += len(uploaded_files)
            
            filenames = ", ".join([uf.name for uf in uploaded_files])
            st.session_state.messages.append({"role": "user", "content": f"*[Uploaded Images: {filenames}]*"})
            if not user_text:
                if len(uploaded_files) > 1:
                    user_text = "Please compare these medical images and highlight any differences or progression."
                else:
                    user_text = "Please analyze this medical image."

    # Process response
    with st.chat_message("assistant"):
        try:
            answer = ""
            # Route 1: Image Analysis / Multi-scan comparison
            if uploaded_files:
                content = [{"type": "text", "text": f"Respond in this style: {persona}. Then provide 3 'Suggested Follow-ups:' at the end.\n\n{user_text}"}]
                for uf in uploaded_files:
                    b64 = encode_image(uf)
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                
                message = HumanMessage(content=content)
                response = vision_llm.invoke([message])
                answer = response.content
                st.markdown(answer)
                st.session_state.estimated_tokens += len(answer.split()) * 2
            
            # Route 2: Standard Text RAG
            else:
                if db is None:
                    st.error("Vector database is not loaded.")
                    st.stop()
                    
                docs = db.similarity_search(user_text, k=3)
                
                context_blocks = []
                for idx, doc in enumerate(docs):
                    source = doc.metadata.get("source", "Unknown Source")
                    page = doc.metadata.get("page", "Unknown Page")
                    context_blocks.append(f"[Source {idx+1}: {os.path.basename(source)}, Page: {page}]\n{doc.page_content}")
                
                full_context = "\n\n".join(context_blocks)
                formatted_prompt = prompt_template.format(context=full_context, question=user_text, persona=persona)
                
                response = llm.invoke(formatted_prompt)
                answer = response.content
                st.markdown(answer)
                st.session_state.estimated_tokens += len(answer.split()) * 2
                
                with st.expander("📚 View Cited Sources"):
                    for idx, doc in enumerate(docs):
                        source = doc.metadata.get("source", "Unknown Source")
                        page = doc.metadata.get("page", "Unknown Page")
                        st.info(f"**{os.path.basename(source)} (Page {page})**\n\n{doc.page_content}")
                        
        except Exception as e:
            st.error(f"An error occurred: {e}")
            answer = "Sorry, I encountered an error while processing your request."
                
    if answer:
        st.session_state.messages.append({"role": "assistant", "content": answer})
