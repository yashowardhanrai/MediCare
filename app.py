import os
import time
import tempfile
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="AI Smart Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------------------------------------------
# CACHE MODELS (VERY IMPORTANT)
# ---------------------------------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    return ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant"
    )

# ---------------------------------------------------
# SESSION STATE
# ---------------------------------------------------
if "chat" not in st.session_state:
    st.session_state.chat = []

if "vectors" not in st.session_state:
    st.session_state.vectors = None

if "db_ready" not in st.session_state:
    st.session_state.db_ready = False


# ---------------------------------------------------
# MAIN CLASS
# ---------------------------------------------------
class SmartRAG:

    def __init__(self):
        self.emb = load_embeddings()
        self.llm = load_llm()

    # -----------------------------------------------
    # LOAD DOCUMENTS
    # -----------------------------------------------
    def load_docs(self, files):
        docs = []

        for f in files:
            ext = f.name.split(".")[-1].lower()

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix="." + ext
            ) as tmp:
                tmp.write(f.read())
                path = tmp.name

            if ext == "pdf":
                loader = PyPDFLoader(path)

            elif ext == "txt":
                loader = TextLoader(path, encoding="utf-8")

            elif ext == "docx":
                loader = Docx2txtLoader(path)

            else:
                continue

            docs.extend(loader.load())

        return docs

    # -----------------------------------------------
    # VECTOR DB
    # -----------------------------------------------
    def create_db(self, files):
        docs = self.load_docs(files)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(docs)

        st.session_state.vectors = FAISS.from_documents(
            chunks,
            self.emb
        )

        st.session_state.db_ready = True

    # -----------------------------------------------
    # PROMPTS
    # -----------------------------------------------
    def get_prompt(self, mode):

        base = """
Use ONLY provided context.
If answer is missing, say:
'Information not found in uploaded documents.'
Context:
{context}

User Input:
{input}
"""

        prompts = {

            "Ask Question":
            base + "\nAnswer clearly and professionally.",

            "Summarize":
            base + "\nCreate concise bullet summary.",

            "Generate Notes":
            base + "\nCreate exam-ready notes with headings, bullets and key points.",

            "Quiz Generator":
            base + "\nCreate 10 MCQs with options and answers."

        }

        return ChatPromptTemplate.from_template(
            prompts[mode]
        )

    # -----------------------------------------------
    # ASK MODEL
    # -----------------------------------------------
    def run_chain(self, query, mode):

        retriever = st.session_state.vectors.as_retriever(
            search_kwargs={"k": 4}
        )

        chain = (
            {
                "context": retriever,
                "input": RunnablePassthrough()
            }
            | self.get_prompt(mode)
            | self.llm
            | StrOutputParser()
        )

        return chain.invoke(query)

    # -----------------------------------------------
    # AUTO FEATURES
    # -----------------------------------------------
    def auto_action(self, mode):

        prompts = {
            "Summarize":
            "Summarize the uploaded documents.",

            "Generate Notes":
            "Generate notes from uploaded documents.",

            "Quiz Generator":
            "Generate quiz from uploaded documents."
        }

        if mode in prompts:

            with st.spinner("Generating..."):

                start = time.time()

                ans = self.run_chain(
                    prompts[mode],
                    mode
                )

                st.session_state.chat.append(
                    {
                        "role": "assistant",
                        "content": ans
                    }
                )

                st.success(
                    f"Done in {time.time()-start:.2f}s"
                )

    # -----------------------------------------------
    # DOWNLOAD CHAT
    # -----------------------------------------------
    def export_chat(self):
        lines = []

        for m in st.session_state.chat:
            lines.append(
                f"{m['role'].upper()}: {m['content']}"
            )

        return "\n\n".join(lines)

    # -----------------------------------------------
    # UI
    # -----------------------------------------------
    def ui(self):

        st.title("🎓 AI Smart Knowledge Assistant")
        st.caption(
            "Capstone Project | Multi-Document RAG using Groq + FAISS + Streamlit"
        )

        # -------------------------------------------
        # SIDEBAR
        # -------------------------------------------
        with st.sidebar:

            st.header("⚙ Controls")

            mode = st.selectbox(
                "Choose Mode",
                [
                    "Ask Question",
                    "Summarize",
                    "Generate Notes",
                    "Quiz Generator"
                ]
            )

            files = st.file_uploader(
                "Upload PDF / TXT / DOCX",
                type=["pdf", "txt", "docx"],
                accept_multiple_files=True
            )

            if st.button("📦 Create Vector Database"):

                if files:

                    with st.spinner("Processing files..."):
                        self.create_db(files)

                    st.success("Database Ready")

                else:
                    st.warning("Upload files first.")

            st.markdown("---")

            # AUTO BUTTONS
            if mode != "Ask Question":

                if st.button("🚀 Run Selected Mode"):

                    if not st.session_state.db_ready:
                        st.warning("Create database first.")
                    else:
                        self.auto_action(mode)

            st.markdown("---")

            if st.button("🧹 Reset"):

                st.session_state.chat = []
                st.session_state.vectors = None
                st.session_state.db_ready = False
                st.rerun()

            st.download_button(
                "⬇ Download Chat",
                self.export_chat(),
                file_name="chat_history.txt"
            )

            st.markdown("---")
            st.info(
                "Features:\n\n"
                "• Ask Questions\n"
                "• Summarize Docs\n"
                "• Generate Notes\n"
                "• Quiz Generator"
            )

        # -------------------------------------------
        # CHAT HISTORY
        # -------------------------------------------
        for msg in st.session_state.chat:

            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        # -------------------------------------------
        # ASK QUESTION MODE ONLY
        # -------------------------------------------
        if mode == "Ask Question":

            q = st.chat_input(
                "Ask from uploaded documents..."
            )

            if q:

                st.session_state.chat.append(
                    {
                        "role": "user",
                        "content": q
                    }
                )

                with st.chat_message("user"):
                    st.write(q)

                if not st.session_state.db_ready:
                    st.warning("Create vector DB first.")
                    return

                with st.spinner("Thinking..."):

                    start = time.time()

                    ans = self.run_chain(
                        q,
                        mode
                    )

                with st.chat_message("assistant"):
                    st.write(ans)

                st.session_state.chat.append(
                    {
                        "role": "assistant",
                        "content": ans
                    }
                )

                st.caption(
                    f"Response Time: "
                    f"{time.time()-start:.2f}s | "
                    f"{datetime.now().strftime('%H:%M:%S')}"
                )


# ---------------------------------------------------
# RUN
# ---------------------------------------------------
if __name__ == "__main__":
    SmartRAG().ui()