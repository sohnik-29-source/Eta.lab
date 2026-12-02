
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from supabase import create_client
from io import BytesIO
from collections import Counter
import requests
import re
import random
import uuid


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Pink Blossom AI",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PREMIUM PINK 3D THEME
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --pink: #d879a8;
    --deep-pink: #b75d91;
    --lavender: #a58bd5;
    --light-pink: #fff0f7;
    --cream: #fffafd;
    --text: #59445e;
}

/* Main background */

.stApp {
    background:
        radial-gradient(circle at 5% 10%, #f9d9eb 0%, transparent 28%),
        radial-gradient(circle at 95% 15%, #e5dcff 0%, transparent 30%),
        radial-gradient(circle at 50% 100%, #fce6f0 0%, transparent 35%),
        linear-gradient(135deg, #fffafd, #f8f2ff, #fff5fa);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

/* Floating background glow */

.stApp::before {
    content: "";
    position: fixed;
    width: 260px;
    height: 260px;
    left: -100px;
    top: 15%;
    background: #f4b9d9;
    filter: blur(90px);
    border-radius: 50%;
    opacity: .5;
    pointer-events: none;
    animation: floatGlow 10s ease-in-out infinite alternate;
    z-index: 0;
}

.stApp::after {
    content: "";
    position: fixed;
    width: 280px;
    height: 280px;
    right: -100px;
    bottom: 5%;
    background: #d6c6fa;
    filter: blur(95px);
    border-radius: 50%;
    opacity: .5;
    pointer-events: none;
    animation: floatGlow 12s ease-in-out infinite alternate-reverse;
    z-index: 0;
}

@keyframes floatGlow {
    from { transform: translateY(-20px) scale(.9); }
    to { transform: translateY(35px) scale(1.15); }
}

/* Main layout */

.block-container {
    max-width: 1280px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    position: relative;
    z-index: 1;
}

/* Typography */

h1, h2, h3 {
    color: #875477 !important;
    font-family: 'Playfair Display', serif !important;
}

p, label, li {
    color: #66536b;
}

.small-muted {
    color: #987c99;
    font-size: .9rem;
}

/* Hero section */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        120deg,
        #d879a8 0%,
        #ba91d6 55%,
        #e9a9ca 100%
    );
    padding: 46px 42px;
    border-radius: 30px;
    margin-bottom: 30px;
    box-shadow:
        0 22px 50px rgba(178, 105, 157, .28),
        0 8px 15px rgba(178, 105, 157, .12),
        inset 0 2px 2px rgba(255,255,255,.45);
    animation: heroEnter 1s ease;
    transform-style: preserve-3d;
}

.hero::before {
    content: "✿";
    position: absolute;
    right: 45px;
    top: -55px;
    font-size: 220px;
    color: rgba(255,255,255,.17);
    animation: flowerFloat 8s ease-in-out infinite;
}

.hero::after {
    content: "✧";
    position: absolute;
    right: 210px;
    bottom: 10px;
    font-size: 65px;
    color: rgba(255,255,255,.4);
    animation: sparkle 4s ease-in-out infinite;
}

.hero h1 {
    color: white !important;
    font-size: 2.8rem;
    position: relative;
    z-index: 2;
    margin: 0;
}

.hero p {
    color: #fff5fb;
    font-size: 1.05rem;
    position: relative;
    z-index: 2;
    margin-top: 10px;
}

@keyframes heroEnter {
    from {
        opacity: 0;
        transform: translateY(25px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes flowerFloat {
    0%, 100% { transform: rotate(-10deg) translateY(0); }
    50% { transform: rotate(12deg) translateY(15px); }
}

@keyframes sparkle {
    0%, 100% { opacity: .3; transform: scale(.8); }
    50% { opacity: 1; transform: scale(1.2); }
}

/* Section cards */

.section-card {
    background: rgba(255,255,255,.78);
    border: 1px solid rgba(232,190,219,.7);
    border-radius: 24px;
    padding: 23px;
    box-shadow:
        0 12px 28px rgba(177,115,162,.12),
        inset 0 1px 1px rgba(255,255,255,.9);
    backdrop-filter: blur(14px);
    transition: all .35s ease;
}

.section-card:hover {
    transform: translateY(-6px);
    box-shadow:
        0 20px 38px rgba(177,115,162,.22),
        inset 0 1px 1px white;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #ffffff, #fff0f7);
    border: 1px solid #f1d5e8;
    border-radius: 22px;
    padding: 22px;
    box-shadow:
        0 12px 24px rgba(180,115,163,.13),
        inset 0 1px 1px white;
    transition: all .35s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-8px) scale(1.025);
    box-shadow: 0 20px 35px rgba(180,115,163,.25);
}

[data-testid="stMetricValue"] {
    color: #b75d91 !important;
    font-weight: 800;
}

[data-testid="stMetricLabel"] {
    color: #85657f !important;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(120deg, #d879a8, #a58bd5);
    color: white !important;
    border: none;
    border-radius: 15px;
    padding: 11px 23px;
    font-weight: 700;
    box-shadow:
        0 8px 18px rgba(183,112,166,.25),
        inset 0 1px 1px rgba(255,255,255,.4);
    transition: all .3s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-4px) scale(1.02);
    box-shadow: 0 15px 28px rgba(183,112,166,.35);
    background: linear-gradient(120deg, #c7689b, #9276c9);
}

.stButton > button:active {
    transform: translateY(1px) scale(.98);
}

/* Inputs */

.stTextInput input,
.stTextArea textarea,
.stChatInput textarea {
    background: rgba(255,255,255,.9) !important;
    border: 1px solid #e9cde1 !important;
    border-radius: 15px !important;
    color: #57435b !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: #cf85b5 !important;
    box-shadow: 0 0 0 3px rgba(207,133,181,.15) !important;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,.78);
    border: 2px dashed #dca3c8;
    border-radius: 23px;
    padding: 17px;
    box-shadow: 0 8px 22px rgba(180,115,163,.08);
    transition: all .35s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #a88bd5;
    background: #fff5fa;
    transform: translateY(-3px);
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 9px;
    background: rgba(255,255,255,.72);
    padding: 9px;
    border-radius: 18px;
    box-shadow: 0 7px 20px rgba(160,110,160,.1);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 12px;
    color: #896b88;
    font-weight: 700;
    padding: 12px 18px;
    transition: all .3s ease;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(120deg, #d879a8, #ac94d9);
    color: white !important;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background: rgba(255,255,255,.84);
    border: 1px solid #f0d9e9;
    border-radius: 20px;
    padding: 15px;
    box-shadow: 0 7px 18px rgba(180,115,163,.09);
    margin-bottom: 13px;
    transition: all .3s ease;
}

[data-testid="stChatMessage"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 25px rgba(180,115,163,.15);
}

/* Expanders */

[data-testid="stExpander"] {
    background: rgba(255,255,255,.8);
    border: 1px solid #efd7e9;
    border-radius: 17px;
    box-shadow: 0 6px 16px rgba(180,115,163,.08);
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #fff0f7,
        #f1eaff,
        #fff7fb
    );
    border-right: 1px solid #efd8ed;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #a75e91 !important;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 15px;
}

/* Dividers */

hr {
    border-color: #efd9eb !important;
}

/* Footer */

.footer {
    text-align: center;
    padding: 24px;
    color: #a4779c;
    font-size: 14px;
}

/* Mobile */

@media(max-width: 768px) {
    .hero {
        padding: 30px 22px;
    }

    .hero h1 {
        font-size: 2rem;
    }

    .hero::before {
        font-size: 110px;
        right: 10px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

/* Respect reduced-motion preferences */

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SUPABASE CONNECTION
# =========================================================

@st.cache_resource
def get_supabase():

    try:
        url = st.secrets["SUPABASE_URL"].strip()
        key = st.secrets["SUPABASE_KEY"].strip()

        return create_client(url, key)

    except Exception as e:
        print("Supabase connection error:", e)
        return None


supabase = get_supabase()
SUPABASE_CONNECTED = supabase is not None


# =========================================================
# SUPABASE DATABASE FUNCTIONS
# =========================================================

def save_pdf_to_supabase(uploaded_file):

    if not supabase:
        raise Exception("Supabase is not connected.")

    file_id = str(uuid.uuid4())

    safe_name = re.sub(
        r"[^A-Za-z0-9._-]",
        "_",
        uploaded_file.name
    )

    storage_path = f"{file_id}_{safe_name}"

    file_bytes = uploaded_file.getvalue()

    # Upload PDF to Supabase Storage

    supabase.storage.from_("pdf-documents").upload(
        storage_path,
        file_bytes,
        file_options={
            "content-type": "application/pdf",
            "upsert": "false"
        }
    )

    # Insert PDF details into database

    result = supabase.table("documents").insert({
        "file_name": uploaded_file.name,
        "storage_path": storage_path
    }).execute()

    if not result.data:
        raise Exception("PDF uploaded, but database record was not returned.")

    return result.data[0]


def get_saved_documents():

    result = (
        supabase.table("documents")
        .select("*")
        .order("uploaded_at", desc=True)
        .execute()
    )

    return result.data or []


def download_saved_pdf(storage_path):

    return supabase.storage.from_(
        "pdf-documents"
    ).download(storage_path)


def save_chat_to_supabase(document_id, question, answer):

    data = {
        "question": question,
        "answer": answer
    }

    if document_id is not None:
        data["document_id"] = document_id

    supabase.table("chat_history").insert(data).execute()


def get_saved_chat():

    result = (
        supabase.table("chat_history")
        .select("*")
        .order("created_at", desc=False)
        .execute()
    )

    return result.data or []


# =========================================================
# PDF TEXT EXTRACTION
# =========================================================

def split_text(text, page, filename, chunk_size=850, overlap=120):

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(len(text), start + chunk_size)
        piece = text[start:end].strip()

        if piece:
            chunks.append({
                "text": piece,
                "page": page,
                "file": filename
            })

        if end == len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def extract_pdf(uploaded_file):

    reader = PdfReader(uploaded_file)
    pages = []

    for page_num, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        pages.append((page_num, text))

    return pages


# =========================================================
# BUILD SEARCH INDEX
# =========================================================

def build_index(chunks):

    if not chunks:
        return None, None

    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True
    )

    try:
        matrix = vectorizer.fit_transform(texts)
        return vectorizer, matrix

    except ValueError:
        return None, None


def rebuild_index():

    vectorizer, matrix = build_index(
        st.session_state.chunks
    )

    st.session_state.vectorizer = vectorizer
    st.session_state.matrix = matrix


# =========================================================
# RESTORE SAVED PDFS
# =========================================================

def restore_saved_documents():

    if not SUPABASE_CONNECTED:
        return

    if st.session_state.cloud_documents_loaded:
        return

    try:

        documents = get_saved_documents()

        for document in documents:

            storage_path = document.get("storage_path")

            if not storage_path:
                continue

            try:

                pdf_bytes = download_saved_pdf(storage_path)

                pages = extract_pdf(
                    BytesIO(pdf_bytes)
                )

                file_chunks = []

                for page_num, text in pages:

                    file_chunks.extend(
                        split_text(
                            text,
                            page_num,
                            document["file_name"]
                        )
                    )

                if file_chunks:

                    st.session_state.chunks.extend(
                        file_chunks
                    )

                    st.session_state.files.append(
                        document["file_name"]
                    )

                    st.session_state.document_ids.append(
                        document["id"]
                    )

            except Exception as e:

                st.warning(
                    f"Could not restore {document['file_name']}: {e}"
                )

        rebuild_index()
        st.session_state.cloud_documents_loaded = True

    except Exception as e:

        st.error(
            f"Could not retrieve saved documents: {e}"
        )


# =========================================================
# RESTORE CHAT HISTORY
# =========================================================

def restore_chat_history():

    if not SUPABASE_CONNECTED:
        return

    if st.session_state.chat_loaded:
        return

    try:

        records = get_saved_chat()
        restored_chat = []

        for record in records:

            restored_chat.append({
                "role": "user",
                "content": record["question"]
            })

            restored_chat.append({
                "role": "assistant",
                "content": record["answer"]
            })

        st.session_state.chat = restored_chat
        st.session_state.chat_loaded = True

    except Exception as e:

        st.warning(
            f"Could not restore chat history: {e}"
        )


# =========================================================
# RETRIEVE RELEVANT PDF CONTENT
# =========================================================

def retrieve(question, top_k=6):

    chunks = st.session_state.chunks
    vectorizer = st.session_state.vectorizer
    matrix = st.session_state.matrix

    if not chunks or vectorizer is None or matrix is None:
        return []

    question = question.strip()

    if not question:
        return []

    qvec = vectorizer.transform([question])

    scores = cosine_similarity(
        qvec,
        matrix
    ).flatten()

    order = scores.argsort()[::-1]

    results = []

    for i in order:

        if scores[i] > 0:
            results.append(
                (chunks[i], float(scores[i]))
            )

        if len(results) >= top_k:
            break

    return results


# =========================================================
# OLLAMA AI ANSWER
# =========================================================

def ollama_answer(question, matches, model, base_url):

    if not matches:
        return (
            "This information is not available "
            "in the uploaded documents."
        )

    context = "\n\n".join(
        f"DOCUMENT: {m['file']}\n"
        f"PAGE: {m['page']}\n"
        f"CONTENT: {m['text']}"
        for m, score in matches
    )

    prompt = f"""
You are an expert academic PDF study assistant.

Answer the student's question using ONLY the uploaded document content.

IMPORTANT RULES:

1. Never use outside knowledge.
2. Never invent facts.
3. If the answer is not present in the context, say:
   "This information is not available in the uploaded documents."
4. Explain concepts in simple student-friendly English.
5. Use headings and bullet points when useful.
6. Give complete explanations based on available text.
7. Include examples only if the document provides them.
8. Keep the answer relevant to the question.

UPLOADED DOCUMENT CONTENT:

{context}

STUDENT QUESTION:

{question}

ANSWER:
"""

    response = requests.post(
        base_url.rstrip("/") + "/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 700
            }
        },
        timeout=180
    )

    response.raise_for_status()

    answer = response.json().get(
        "response",
        ""
    ).strip()

    if not answer:
        return "The AI model returned an empty answer. Please try again."

    return answer


# =========================================================
# NON-AI ANSWER
# =========================================================

def grounded_answer(question, matches):

    if not matches:
        return (
            "This information is not available "
            "in the uploaded documents."
        )

    pieces = []

    for chunk, score in matches:

        pieces.append(
            f"**{chunk['file']} — Page {chunk['page']}**\n\n"
            f"{chunk['text']}"
        )

    return (
        "AI generation is disabled. Here are the most relevant "
        "passages retrieved from your uploaded PDF.\n\n"
        + "\n\n---\n\n".join(pieces)
    )


# =========================================================
# DOCUMENT SUMMARY
# =========================================================

def make_summary():

    chunks = st.session_state.chunks

    if not chunks:
        return ""

    all_sentences = []

    for c in chunks:

        sentences = re.split(
            r"(?<=[.!?])\s+",
            c["text"]
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if len(sentence.split()) >= 7:

                all_sentences.append(
                    (sentence, c["file"], c["page"])
                )

    if not all_sentences:
        return (
            "No readable text was found. "
            "Scanned PDFs may need OCR."
        )

    corpus = [x[0] for x in all_sentences]

    vec = TfidfVectorizer(
        stop_words="english",
        max_features=20000
    )

    try:
        mat = vec.fit_transform(corpus)

    except ValueError:
        return "Not enough readable text to generate a summary."

    scores = mat.sum(axis=1).A1

    chosen = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:min(12, len(scores))]

    chosen = sorted(chosen)

    return "\n\n".join(
        f"- {all_sentences[i][0]} "
        f"*(Source: {all_sentences[i][1]}, "
        f"page {all_sentences[i][2]})*"
        for i in chosen
    )


# =========================================================
# PRACTICE QUIZ GENERATOR
# =========================================================

def generate_quiz():

    chunks = st.session_state.chunks

    if not chunks:
        return []

    stopwords = {
        "about", "after", "again", "being", "between",
        "could", "during", "every", "first", "found",
        "their", "there", "these", "those", "which",
        "where", "while", "would", "should", "other",
        "under", "using", "without", "because", "through",
        "before", "following", "however", "therefore",
        "another", "important", "example", "result",
        "also", "from", "that", "this", "with", "were",
        "when", "what", "than", "then", "they", "them",
        "such", "into", "more", "some", "each", "only",
        "very", "many"
    }

    sentences = []

    for chunk in chunks:

        parts = re.split(
            r"(?<=[.!?])\s+",
            chunk["text"]
        )

        for sentence in parts:

            sentence = sentence.strip()

            if len(sentence.split()) < 9:
                continue

            words = re.findall(
                r"\b[A-Za-z][A-Za-z-]{4,}\b",
                sentence
            )

            useful_words = [
                word for word in words
                if word.lower() not in stopwords
                and not word.isupper()
            ]

            if useful_words:

                sentences.append({
                    "sentence": sentence,
                    "words": useful_words,
                    "file": chunk["file"],
                    "page": chunk["page"]
                })

    if not sentences:
        return []

    all_words = [
        word.lower()
        for item in sentences
        for word in item["words"]
    ]

    word_counts = Counter(all_words)
    candidate_words = list(set(all_words))

    if len(candidate_words) < 4:
        return []

    random.shuffle(sentences)

    quiz = []
    used_sentences = set()

    for item in sentences:

        if len(quiz) >= 5:
            break

        sentence = item["sentence"]

        if sentence.lower() in used_sentences:
            continue

        possible_answers = sorted(
            set(item["words"]),
            key=lambda word: word_counts[word.lower()]
        )

        answer = possible_answers[0]

        distractors = [
            word for word in candidate_words
            if word.lower() != answer.lower()
            and not re.search(
                r"\b" + re.escape(word) + r"\b",
                sentence,
                re.IGNORECASE
            )
        ]

        if len(distractors) < 3:
            continue

        options = random.sample(distractors, 3)
        options.append(answer)
        random.shuffle(options)

        question_text = re.sub(
            r"\b" + re.escape(answer) + r"\b",
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE
        )

        quiz.append({
            "question": question_text,
            "options": options,
            "answer": answer,
            "file": item["file"],
            "page": item["page"]
        })

        used_sentences.add(sentence.lower())

    return quiz


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "chunks": [],
    "vectorizer": None,
    "matrix": None,
    "files": [],
    "document_ids": [],
    "chat": [],
    "ollama_enabled": False,
    "quiz": [],
    "summary": "",
    "cloud_documents_loaded": False,
    "chat_loaded": False
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# RESTORE CLOUD DATA
# =========================================================

if SUPABASE_CONNECTED:

    restore_saved_documents()
    restore_chat_history()


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">

<h1>🌸 Pink Blossom AI</h1>

<p style="font-size:20px;">
Your little AI-powered study space ♡
</p>

<p>
Upload your notes, ask questions, discover important concepts
and prepare for exams beautifully.
</p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🌸 Pink Blossom AI")
    st.caption("Your personal study companion ♡")

    st.divider()

    st.markdown("### ⚙️ Settings")

    if SUPABASE_CONNECTED:
        st.success("☁️ Supabase Connected")
    else:
        st.warning("Supabase Not Connected")

    st.divider()

    st.markdown("### ✨ AI Settings")

    use_ollama = st.toggle(
        "Use Ollama AI",
        value=st.session_state.ollama_enabled
    )

    st.session_state.ollama_enabled = use_ollama

    ollama_model = st.text_input(
        "Ollama model",
        value="llama3.2"
    )

    ollama_url = st.text_input(
        "Ollama URL",
        value="http://localhost:11434"
    )

    st.caption(
        "Ollama must be running on a server reachable by this app."
    )

    st.divider()

    st.markdown("### 📚 Your Documents")

    if st.session_state.files:

        for f in st.session_state.files:
            st.write("📄 " + f)

    else:
        st.caption("No PDFs uploaded yet.")

    st.divider()

    if st.button(
        "🗑️ Clear current session",
        use_container_width=True
    ):

        st.session_state.chunks = []
        st.session_state.vectorizer = None
        st.session_state.matrix = None
        st.session_state.files = []
        st.session_state.document_ids = []
        st.session_state.chat = []
        st.session_state.quiz = []
        st.session_state.summary = ""

        st.session_state.cloud_documents_loaded = True

        st.rerun()

    st.caption(
        "Clearing this session does not delete cloud records."
    )

    st.divider()

    st.markdown("""
    <div style="
        background:rgba(255,255,255,.65);
        padding:15px;
        border-radius:15px;
        border:1px solid #efd8ed;
    ">
        <p style="color:#a75e91;font-weight:700;margin:0;">
        ♡ Your study space
        </p>
        <p style="font-size:12px;margin-top:7px;">
        Your PDFs and chat history can be saved in Supabase.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# DASHBOARD
# =========================================================

st.markdown("## ✨ Welcome to your study dashboard")

st.caption(
    "Everything you need to study smarter, in one beautiful place."
)

# Dashboard statistics

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "📚 PDF Documents",
        len(st.session_state.files)
    )

with c2:
    st.metric(
        "🧩 Text Chunks",
        len(st.session_state.chunks)
    )

with c3:
    st.metric(
        "💬 Chat Messages",
        len(st.session_state.chat)
    )


st.divider()


# =========================================================
# UPLOAD PDFS
# =========================================================

st.markdown("## 📖 Upload your study materials")

st.markdown("""
<div class="section-card">
    <h3>🌷 Your digital study library</h3>
    <p>
    Upload your lecture notes, textbooks and study materials.
    Your documents will be processed so you can ask questions
    and generate summaries.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")

uploads = st.file_uploader(
    "Choose your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button(
    "✨ Process my PDFs",
    type="primary",
    disabled=not uploads,
    use_container_width=True
):

    new_chunks = []

    progress = st.progress(0)

    for idx, file in enumerate(uploads):

        try:

            pages = extract_pdf(file)

            file_chunks = []

            for page_num, text in pages:

                file_chunks.extend(
                    split_text(
                        text,
                        page_num,
                        file.name
                    )
                )

            if file_chunks:

                if SUPABASE_CONNECTED:

                    try:

                        saved_document = save_pdf_to_supabase(file)

                        st.session_state.document_ids.append(
                            saved_document["id"]
                        )

                        st.session_state.files.append(
                            file.name
                        )

                        st.success(
                            f"🌸 {file.name} saved to Supabase!"
                        )

                    except Exception as e:

                        st.error(
                            f"Cloud saving failed for {file.name}: {e}"
                        )

                else:

                    st.warning(
                        "Supabase is not connected. "
                        "This PDF is available only in this session."
                    )

                    st.session_state.files.append(file.name)

                new_chunks.extend(file_chunks)

            else:

                st.warning(
                    f"{file.name}: No selectable text found. "
                    "It may be a scanned PDF."
                )

        except Exception as e:

            st.error(
                f"Could not process {file.name}: {e}"
            )

        progress.progress(
            (idx + 1) / len(uploads)
        )

    if new_chunks:

        st.session_state.chunks.extend(new_chunks)

        rebuild_index()

        st.session_state.quiz = []
        st.session_state.summary = ""

        st.success(
            f"✨ Successfully processed {len(uploads)} selected PDF(s)!"
        )

    st.rerun()


# =========================================================
# DOCUMENT STATISTICS
# =========================================================

if st.session_state.chunks:

    st.markdown("## 💗 Your study collection")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "📚 PDF documents",
        len(st.session_state.files)
    )

    c2.metric(
        "🧩 Text chunks",
        len(st.session_state.chunks)
    )

    c3.metric(
        "📄 Indexed pages",
        len(set(
            (x["file"], x["page"])
            for x in st.session_state.chunks
        ))
    )

else:

    st.info(
        "🌸 Upload a PDF and click Process my PDFs to get started."
    )


st.divider()


# =========================================================
# MAIN TABS
# =========================================================

tab_chat, tab_summary, tab_quiz, tab_about = st.tabs([
    "💬 Ask your PDF",
    "📝 Summary",
    "🧠 Practice Quiz",
    "🌸 About"
])


# =========================================================
# ASK YOUR PDF
# =========================================================

with tab_chat:

    st.markdown("## 💬 Let's study together!")

    st.caption(
        "Ask questions about your uploaded PDF documents."
    )

    if st.session_state.ollama_enabled:
        st.success("✨ AI answer generation is enabled.")
    else:
        st.info(
            "Ollama is disabled. Enable it in the sidebar "
            "for conversational AI answers."
        )

    # Display chat

    for item in st.session_state.chat:

        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.chat_input(
        "Ask anything from your uploaded PDF... ♡"
    )

    if question:

        if not st.session_state.chunks:

            st.warning(
                "Please upload and process a PDF first."
            )

        else:

            st.session_state.chat.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "🌸 Searching your PDF and preparing your answer..."
                ):

                    matches = retrieve(
                        question,
                        top_k=6
                    )

                    if not matches:

                        answer = (
                            "I could not find relevant information "
                            "in your uploaded PDFs. "
                            "Try using different keywords."
                        )

                    elif st.session_state.ollama_enabled:

                        try:

                            answer = ollama_answer(
                                question,
                                matches,
                                ollama_model,
                                ollama_url
                            )

                        except requests.exceptions.ConnectionError:

                            answer = grounded_answer(
                                question,
                                matches
                            )

                            st.error(
                                "Cannot connect to Ollama. "
                                "Check your Ollama server."
                            )

                        except requests.exceptions.Timeout:

                            answer = grounded_answer(
                                question,
                                matches
                            )

                            st.error(
                                "Ollama took too long to respond."
                            )

                        except Exception as e:

                            answer = grounded_answer(
                                question,
                                matches
                            )

                            st.error(
                                f"AI error: {e}"
                            )

                    else:

                        answer = grounded_answer(
                            question,
                            matches
                        )

                    st.markdown(answer)

                    if matches:

                        with st.expander("🌷 View PDF sources"):

                            for chunk, score in matches:

                                st.markdown(
                                    f"**{chunk['file']} — Page {chunk['page']}**"
                                )

                                st.caption(
                                    f"Relevance: {score:.3f}"
                                )

                                st.write(chunk["text"])

            st.session_state.chat.append({
                "role": "assistant",
                "content": answer
            })

            # Save chat in Supabase

            if SUPABASE_CONNECTED:

                try:

                    document_id = (
                        st.session_state.document_ids[0]
                        if st.session_state.document_ids
                        else None
                    )

                    save_chat_to_supabase(
                        document_id,
                        question,
                        answer
                    )

                except Exception as e:

                    st.error(
                        f"Could not save chat history: {e}"
                    )


# =========================================================
# SUMMARY
# =========================================================

with tab_summary:

    st.markdown("## 📝 Your beautiful study summary")

    st.caption(
        "Find the important ideas and key points from your PDFs."
    )

    if st.button(
        "✨ Generate summary",
        disabled=not st.session_state.chunks,
        use_container_width=True
    ):

        with st.spinner("🌸 Preparing your summary..."):

            st.session_state.summary = make_summary()

    if st.session_state.summary:

        st.markdown(
            f"""
            <div class="section-card">
                <h3>💗 Important points</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(st.session_state.summary)

        st.download_button(
            "⬇️ Download summary",
            st.session_state.summary,
            file_name="pdf_summary.md",
            use_container_width=True
        )


# =========================================================
# PRACTICE QUIZ
# =========================================================

with tab_quiz:

    st.markdown("## 🧠 Test your knowledge")

    st.caption(
        "Practice with multiple-choice questions generated from your PDFs."
    )

    if st.button(
        "🌸 Generate practice questions",
        disabled=not st.session_state.chunks,
        use_container_width=True
    ):

        with st.spinner("✨ Creating your questions..."):

            st.session_state.quiz = generate_quiz()

    if st.session_state.quiz:

        for i, q in enumerate(
            st.session_state.quiz,
            1
        ):

            with st.expander(
                f"🌷 Question {i}",
                expanded=True
            ):

                st.markdown(
                    f"**{q['question']}**"
                )

                for j, option in enumerate(
                    q["options"],
                    1
                ):

                    st.write(
                        f"{j}. {option}"
                    )

                st.success(
                    f"Correct answer: {q['answer']}"
                )

                st.caption(
                    f"Source: {q['file']} | Page: {q['page']}"
                )

        quiz_text = ""

        for i, q in enumerate(
            st.session_state.quiz,
            1
        ):

            quiz_text += (
                f"\nQuestion {i}: {q['question']}\n"
            )

            for j, option in enumerate(
                q["options"],
                1
            ):

                quiz_text += f"{j}. {option}\n"

            quiz_text += f"Answer: {q['answer']}\n"

            quiz_text += (
                f"Source: {q['file']}, Page: {q['page']}\n"
            )

        st.download_button(
            "⬇️ Download Practice Questions",
            quiz_text,
            file_name="practice_questions.txt",
            use_container_width=True
        )

    elif st.session_state.chunks:

        st.info(
            "Click Generate practice questions to begin."
        )


# =========================================================
# ABOUT AND SAVED CHAT HISTORY
# =========================================================

with tab_about:

    st.markdown("## 🌸 About Pink Blossom AI")

    st.markdown("""
    <div class="section-card">

    <h3>♡ Your personal AI study companion</h3>

    <p>
    Pink Blossom AI is an intelligent document-based study
    assistant designed to help students understand their
    study materials more easily.
    </p>

    <h3>✨ What can you do?</h3>

    <ul>
        <li>Upload and process PDF documents.</li>
        <li>Ask questions based on uploaded documents.</li>
        <li>Generate summaries and important points.</li>
        <li>Create multiple-choice practice questions.</li>
        <li>Save documents and chat history using Supabase.</li>
    </ul>

    <h3>💻 Technology used</h3>

    <ul>
        <li>Python and Streamlit</li>
        <li>PyPDF</li>
        <li>Scikit-learn and TF-IDF</li>
        <li>Cosine Similarity</li>
        <li>Ollama</li>
        <li>Supabase Database and Storage</li>
    </ul>

    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("## ☁️ Saved Chat History")

    if SUPABASE_CONNECTED:

        try:

            saved_records = get_saved_chat()

            if saved_records:

                st.success(
                    f"💗 {len(saved_records)} saved conversations found."
                )

                for record in reversed(saved_records):

                    with st.expander(
                        "💬 " + record["question"][:100]
                    ):

                        st.markdown("**Your question**")
                        st.write(record["question"])

                        st.markdown("**AI answer**")
                        st.write(record["answer"])

                        st.caption(
                            f"Saved: {record['created_at']}"
                        )

            else:

                st.info("No saved conversations yet.")

        except Exception as e:

            st.error(
                f"Could not load chat history: {e}"
            )

    else:

        st.info(
            "Connect Supabase to access saved chat history."
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div class="footer">

    <div style="font-size:28px;">🌸 ♡ 🌷</div>

    <b>Pink Blossom AI</b>

    <br>

    Your personal AI-powered study companion

    <br><br>

    <span style="font-size:12px;">
    Made with love · Python · Streamlit · Supabase
    </span>

</div>
""", unsafe_allow_html=True)
