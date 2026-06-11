import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv, find_dotenv

from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS

load_dotenv(find_dotenv())

# =========================
# STEP 1: LOCAL LLM (NO API)
# =========================

def load_llm():
    # We no longer need LangChain's LLM wrapper because of HF provider task mismatches
    pass

# =========================
# STEP 2: PROMPT
# =========================

CUSTOM_PROMPT_TEMPLATE = """
Use the context below to answer the question.

If you don't know, say "I don't know".

Context: {context}
Question: {question}

Answer:
"""

def set_custom_prompt():
    return PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

# =========================
# STEP 3: LOAD VECTOR DB
# =========================

DB_FAISS_PATH = "vectorstore/db_faiss"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

# =========================
# STEP 4: RUN QUERY
# =========================

if len(sys.argv) > 1:
    user_query = " ".join(sys.argv[1:])
else:
    user_query = input("Write Query Here: ")

docs = db.similarity_search(user_query, k=3)
context = "\n".join([doc.page_content for doc in docs])

prompt = set_custom_prompt().format(context=context, question=user_query)

# pyrefly: ignore [missing-import]
from langchain_groq import ChatGroq
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5, api_key=os.environ.get("GROQ_API_KEY"))
response = llm.invoke(prompt)

print(f"\n🤖 Chatbot: {response.content}\n")