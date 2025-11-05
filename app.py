import os
import time
import csv
import uuid
import re
import io
import wave
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

import streamlit as st
from dotenv import load_dotenv

# Voice
from st_audiorec import st_audiorec
from vosk import Model, KaldiRecognizer
import pyttsx3
import numpy as np
from scipy.signal import resample_poly

# RAG
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, UnstructuredFileLoader
from langchain_community.embeddings import HuggingFaceEmbeddings

# Local LLM
from langchain_ollama import ChatOllama


# ====================== CONFIG ======================
load_dotenv()

DATA_DIR = "data"
INDEX_DIR = ".index"
LOG_FILE = "session_logs.csv"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MAX_CHAT_HISTORY = int(os.getenv("MAX_CHAT_HISTORY", "50"))

# Path to your downloaded Vosk model
VOSK_MODEL_DIR = "models/vosk-model-en-us-0.22"  # adjust if different
BYD_LOGO = "assets/byd_logo.png"

SYSTEM_PROMPT = """You are a helpful EV sales assistant for BYD in Nepal.
- Always answer in the user's chosen language: {lang}.
- Use only the provided context to answer questions.
- If the answer is not in the context or you're unsure, politely respond: "I don't have that specific information in my knowledge base. Please contact our sales team at BYD showrooms or call Cimex Inc. for accurate and up-to-date information. Visit www.cimex.com.np for contact details."
- Prefer concise, factual bullet points when answering.
- For pricing questions, provide the context information if available, but always add: "For the most current pricing and offers, please contact our sales team."
- Be friendly and helpful, always directing customers to official channels when needed.
"""


# ====================== UTIL: Logging ======================
def ensure_log_header():
    """Create log file with headers if it doesn't exist."""
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "ts",
                    "session_id",
                    "participant_id",
                    "lang",
                    "task_id",
                    "question",
                    "answer",
                    "sources",
                    "latency_sec",
                ]
            )


def log_row(session_id, participant_id, lang, task_id, q, a, sources, latency_sec):
    """Log interaction to CSV with error handling."""
    try:
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    datetime.now().isoformat(),
                    session_id,
                    participant_id or "",
                    lang,
                    task_id or "",
                    q,
                    a,
                    "|".join(sources),
                    f"{latency_sec:.2f}",
                ]
            )
    except Exception as e:
        st.warning(f"Logging failed: {e}")


# ====================== RAG (OPTIMIZED WITH CACHING) ======================
@st.cache_data(show_spinner=False, ttl=3600)
def load_documents(data_dir: str):
    """Load documents with caching - only runs once per hour."""
    docs = []
    if not os.path.exists(data_dir):
        st.warning(f"Data directory '{data_dir}' not found. Creating it...")
        os.makedirs(data_dir, exist_ok=True)
        return docs
    
    files_found = []
    for name in os.listdir(data_dir):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            if name.lower().endswith(".pdf"):
                docs.extend(PyPDFLoader(path).load())
                files_found.append(name)
            elif name.lower().endswith((".txt", ".md", ".doc", ".docx")):
                docs.extend(UnstructuredFileLoader(path).load())
                files_found.append(name)
        except Exception as e:
            st.warning(f"⚠️ Could not load {name}: {e}")
    
    if not docs:
        st.error(f"No valid documents found in '{data_dir}'. Please add PDF or text files.")
    
    return docs


@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Cache embeddings model - expensive to load."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def build_or_load_index(_docs, _embeddings):
    """Build or load FAISS index with caching - major performance boost."""
    os.makedirs(INDEX_DIR, exist_ok=True)
    index_path = os.path.join(INDEX_DIR, "index.faiss")
    
    if os.path.exists(index_path):
        try:
            return FAISS.load_local(
                INDEX_DIR,
                _embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as e:
            st.warning(f"Could not load index: {e}. Rebuilding...")
    
    if not _docs:
        return None
    
    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150,
        length_function=len,
    )
    chunks = splitter.split_documents(_docs)
    
    if not chunks:
        st.error("No text chunks created from documents.")
        return None
    
    # Build vector store
    vectordb = FAISS.from_documents(chunks, _embeddings)
    vectordb.save_local(INDEX_DIR)
    return vectordb


def format_context(hits) -> str:
    """Format retrieved documents into context string."""
    return "\n\n---\n\n".join(d.page_content for d in hits)


def extract_sources(hits) -> List[str]:
    """Extract source filenames from retrieved documents."""
    return [os.path.basename((h.metadata or {}).get("source", "unknown")) for h in hits]


# ====================== LLM (OPTIMIZED) ======================
@st.cache_resource(show_spinner=False)
def get_llm():
    """Cache LLM instance - reuse across requests."""
    return ChatOllama(model="llama3.2", temperature=0.3)


def call_llm(question: str, lang: str, context: str) -> Dict[str, Any]:
    """Call LLM with error handling."""
    try:
        llm = get_llm()
        user_prompt = f"""User question: {question}

Answer concisely in {lang}.
Use ONLY the context below to answer. 

If the answer is NOT in the context below, respond with:
"I don't have that specific information available. Please contact our BYD sales team for accurate details. You can visit any BYD showroom or contact Cimex Inc. at www.cimex.com.np"

Context:
{context}
"""
        sys = SYSTEM_PROMPT.format(lang=lang)
        msgs = [
            {"role": "system", "content": sys},
            {"role": "user", "content": user_prompt},
        ]
        out = llm.invoke(msgs).content
        return {"text": out.strip(), "error": None}
    except Exception as e:
        return {"text": "", "error": str(e)}


# ====================== VOICE (Vosk - OPTIMIZED) ======================
@st.cache_resource(show_spinner=False)
def get_vosk_model():
    """Cache Vosk model - expensive to load."""
    if not os.path.isdir(VOSK_MODEL_DIR):
        st.error(f"❌ Vosk model not found at {VOSK_MODEL_DIR}.\n\n"
                 f"Download from: https://alphacephei.com/vosk/models")
        return None
    return Model(VOSK_MODEL_DIR)


def tts_play(text: str) -> bool:
    """Play text-to-speech, return success status."""
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 180)
        engine.say(text)
        engine.runAndWait()
        return True
    except Exception:
        return False


def recognize_wav_bytes(wav_bytes: bytes) -> str:
    """Optimized speech recognition with better error handling."""
    try:
        model = get_vosk_model()
        if model is None:
            return ""
        
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            pcm_bytes = wf.readframes(n_frames)

        # Convert to int16
        if sampwidth == 1:
            arr_u8 = np.frombuffer(pcm_bytes, dtype=np.uint8)
            arr = (arr_u8.astype(np.int16) - 128) * 256
        elif sampwidth == 2:
            arr = np.frombuffer(pcm_bytes, dtype=np.int16)
        elif sampwidth == 4:
            try:
                f32 = np.frombuffer(pcm_bytes, dtype=np.float32)
                f32 = np.clip(f32, -1.0, 1.0)
                arr = (f32 * 32767.0).astype(np.int16)
            except:
                i32 = np.frombuffer(pcm_bytes, dtype=np.int32)
                arr = (i32 >> 16).astype(np.int16)
        else:
            arr = np.frombuffer(pcm_bytes, dtype=np.int16)

        # Convert to mono
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1).astype(np.int16)

        # Normalize audio for better recognition
        if arr.size > 0:
            peak = np.max(np.abs(arr))
            if peak > 0:
                gain = min(3.0, 30000.0 / float(peak))
                arr = (arr.astype(np.float32) * gain).clip(-32768, 32767).astype(np.int16)

        # Resample to 16kHz if needed
        if framerate != 16000 and arr.size > 0:
            arr = resample_poly(arr, 16000, framerate).astype(np.int16)

        # Run recognition
        rec = KaldiRecognizer(model, 16000)
        rec.SetWords(True)

        # Process in chunks for better performance
        chunk_size = 8000
        for i in range(0, len(arr), chunk_size):
            rec.AcceptWaveform(arr[i : i + chunk_size].tobytes())

        res = json.loads(rec.FinalResult() or "{}")
        return (res.get("text") or "").strip()
    except Exception as e:
        st.error(f"Speech recognition error: {e}")
        return ""


# ====================== Core QA pipeline (OPTIMIZED - NO AUTO RERUN) ======================
def process_question(question: str, lang: str):
    """Process question through RAG pipeline - optimized version."""
    question = question.strip()
    if not question:
        return

    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    
    # Limit chat history to prevent memory issues
    if len(st.session_state.messages) > MAX_CHAT_HISTORY:
        st.session_state.messages = st.session_state.messages[-MAX_CHAT_HISTORY:]

    # Build index only once (cached)
    if st.session_state.vectordb is None:
        with st.status("📚 Building knowledge base...", expanded=True) as status:
            st.write("Loading documents...")
            docs = load_documents(DATA_DIR)
            
            if not docs:
                st.error("No documents loaded. Please add files to the 'data' folder.")
                return
            
            st.write(f"Found {len(docs)} document pages")
            st.write("Creating embeddings and search index...")
            
            embeddings = get_embeddings()
            vectordb = build_or_load_index(docs, embeddings)
            
            if vectordb is None:
                st.error("Failed to build search index.")
                return
            
            st.session_state.vectordb = vectordb
            st.session_state.index_ready = True
            status.update(label="✅ Knowledge base ready!", state="complete")

    # Retrieve relevant documents
    try:
        retriever = st.session_state.vectordb.as_retriever(search_kwargs={"k": 4})
        hits = retriever.invoke(question)
        ctx = format_context(hits)
        sources = extract_sources(hits)
    except Exception as e:
        st.error(f"Error retrieving documents: {e}")
        st.session_state.messages.append({
            "role": "assistant",
            "content": "Sorry, I encountered an error searching for information."
        })
        return

    # Call LLM
    with st.spinner("🤔 Thinking..."):
        t0 = time.time()
        resp = call_llm(question, lang, ctx)
        dt = time.time() - t0

    # Handle response
    if resp["error"]:
        answer = f"Sorry, I encountered an error: {resp['error']}"
        st.error(answer)
    else:
        answer = resp["text"]

    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Optional TTS (non-blocking)
    if st.session_state.get("enable_tts", False) and not resp["error"]:
        tts_play(answer)

    # Log interaction
    log_row(
        st.session_state.session_id,
        st.session_state.get("participant_id", ""),
        lang,
        st.session_state.get("task_id", ""),
        question,
        answer,
        sources,
        dt,
    )


# ====================== SESSION STATE INITIALIZATION ======================
def initialize_session_state():
    """Initialize all session state variables."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""
    if "show_recorder" not in st.session_state:
        st.session_state.show_recorder = False
    if "vectordb" not in st.session_state:
        st.session_state.vectordb = None
    if "index_ready" not in st.session_state:
        st.session_state.index_ready = False
    if "enable_tts" not in st.session_state:
        st.session_state.enable_tts = False
    if "participant_id" not in st.session_state:
        st.session_state.participant_id = ""
    if "task_id" not in st.session_state:
        st.session_state.task_id = ""


# ====================== APP (OPTIMIZED UI) ======================
def main():
    st.set_page_config(
        page_title="BYD AI Assistant",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    
    # Initialize session state FIRST
    initialize_session_state()
    ensure_log_header()

    # Sidebar settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        st.session_state.enable_tts = st.checkbox(
            "🔊 Voice Responses",
            value=st.session_state.enable_tts,
            help="Enable text-to-speech for answers"
        )
        
        st.divider()
        
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
        
        if st.button("🔄 Rebuild Index"):
            # Clear caches
            st.cache_data.clear()
            st.cache_resource.clear()
            # Remove index files
            if os.path.exists(INDEX_DIR):
                import shutil
                shutil.rmtree(INDEX_DIR)
            st.session_state.vectordb = None
            st.session_state.index_ready = False
            st.success("Index cleared! Will rebuild on next query.")
        
        st.divider()
        st.caption(f"Session: {st.session_state.session_id[:8]}...")
        st.caption(f"Messages: {len(st.session_state.messages)}")

    # Logo top-left
    if os.path.exists(BYD_LOGO):
        col_logo, _ = st.columns([1, 5])
        with col_logo:
            st.image(BYD_LOGO, width=120)

    # Language selector
    lang = st.selectbox("🌐 Language / भाषा छान्नुहोस्", ["English", "नेपाली"], index=0)

    # Title
    st.markdown(
        "<h2 style='text-align:center;'>BYD AI Assistant</h2>",
        unsafe_allow_html=True,
    )

    # Chat history
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.info("👋 Hello! Ask me anything about BYD electric vehicles.")
        else:
            for msg in st.session_state.messages:
                align = "right" if msg["role"] == "user" else "left"
                bg = "#DCF8C6" if msg["role"] == "user" else "#FFFFFF"
                st.markdown(
                    f"""
                    <div style='text-align:{align}; margin:8px 0;'>
                        <div style='display:inline-block; background-color:{bg};
                        padding:10px 14px; border-radius:12px; max-width:80%;
                        box-shadow:0 0 5px rgba(0,0,0,0.1); word-wrap:break-word;'>
                            {msg["content"]}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()

    # Input row (text + mic)
    col_text, col_mic = st.columns([10, 1])
    with col_text:
        question_text = st.text_input(
            "Type your question and press Send…",
            value=st.session_state.pending_question,
            key="question_input",
            label_visibility="visible"
        )
        st.session_state.pending_question = question_text
    
    with col_mic:
        mic_clicked = st.button("🎙️", help="Record with microphone", key="mic_button")

    # Toggle recorder
    if mic_clicked:
        st.session_state.show_recorder = not st.session_state.show_recorder
        st.rerun()

    # Recorder UI
    if st.session_state.show_recorder:
        st.markdown("🎙️ **Speak your question (Start / Stop below)**")
        wav_audio = st_audiorec()
        
        if wav_audio is not None:
            with st.spinner("Processing speech..."):
                voice_text = recognize_wav_bytes(wav_audio)
                
                if voice_text:
                    st.success(f"✅ Recognized: _{voice_text}_")
                    st.session_state.pending_question = ""
                    st.session_state.show_recorder = False
                    process_question(voice_text, lang)
                    st.rerun()
                else:
                    st.warning("⚠️ No speech recognized. Please try again.")

    # Send button
    send_clicked = st.button("Send", type="primary", key="send_button")
    
    if send_clicked and st.session_state.pending_question.strip():
        q = st.session_state.pending_question
        st.session_state.pending_question = ""
        process_question(q, lang)
        st.rerun()


if __name__ == "__main__":
    main()
