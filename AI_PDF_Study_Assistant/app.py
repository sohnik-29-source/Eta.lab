
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import re
import random
from collections import Counter

# -------------------- Page Configuration --------------------

st.set_page_config(
    page_title="AI PDF Study Assistant",
    page_icon="📚",
    layout="wide"
)

# -------------------- Styling --------------------

st.markdown("""
<style>
.main {
    background: #f7f9fc;
}
.block-container {
    padding-top: 1.6rem;
    max-width: 1180px;
}
.hero {
    background: linear-gradient(120deg,#173b67,#2867a5);
    color: white;
    padding: 28px 32px;
    border-radius: 18px;
    margin-bottom: 20px;
}
.hero h1 {
    color: white;
    margin: 0;
    font-size: 2.1rem;
}
.hero p {
    color: #e8f1fb;
    margin: 8px 0 0 0;
}
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e6ebf2;
    padding: 14px;
    border-radius: 12px;
}
.answer {
    background: white;
    border: 1px solid #e6ebf2;
    padding: 16px;
    border-radius: 12px;
}
.small-muted {
    color: #64748b;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# -------------------- PDF Text Extraction --------------------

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


# -------------------- Build Search Index --------------------

def build_index(chunks):

    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix


# -------------------- Retrieve Relevant PDF Content --------------------

def retrieve(question, top_k=6):

    chunks = st.session_state.chunks

    if not chunks:
        return []

    question = question.strip()

    if not question:
        return []

    vectorizer = st.session_state.vectorizer
    matrix = st.session_state.matrix

    qvec = vectorizer.transform([question])

    scores = cosine_similarity(qvec, matrix).flatten()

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


# -------------------- Ollama AI Answer --------------------

def ollama_answer(question, matches, model, base_url):

    if not matches:
        return "This information is not available in the uploaded documents."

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
6. Give complete explanations based on the available text.
7. Include examples only if the document provides them.
8. Keep the answer relevant to the student's question.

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

    answer = response.json().get("response", "").strip()

    if not answer:
        return "The AI model returned an empty answer. Please try again."

    return answer


# -------------------- Non-AI Answer --------------------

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
        "passages retrieved from your uploaded PDF. Enable Ollama "
        "in the sidebar for conversational answers.\n\n"
        + "\n\n---\n\n".join(pieces)
    )


# -------------------- Generate Document Summary --------------------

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

        return "No readable text was found in these PDFs. Scanned PDFs may need OCR."

    corpus = [x[0] for x in all_sentences]

    vec = TfidfVectorizer(
        stop_words="english",
        max_features=20000
    )

    mat = vec.fit_transform(corpus)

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


# -------------------- Practice Quiz Generator --------------------

def generate_quiz():

    chunks = st.session_state.chunks

    if not chunks:
        return []

    stopwords = {
        "about", "after", "again", "being", "between", "could",
        "during", "every", "first", "found", "their", "there",
        "these", "those", "which", "where", "while", "would",
        "should", "other", "under", "using", "without", "because",
        "through", "before", "following", "however", "therefore",
        "another", "important", "example", "result", "also",
        "from", "that", "this", "with", "were", "when", "what",
        "than", "then", "they", "them", "such", "into", "more",
        "some", "each", "only", "very", "many"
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


# -------------------- Session State --------------------

defaults = {
    "chunks": [],
    "vectorizer": None,
    "matrix": None,
    "files": [],
    "chat": [],
    "ollama_enabled": False,
    "quiz": [],
    "summary": ""
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# -------------------- Header --------------------

st.markdown("""
<div class="hero">
    <h1>📚 AI PDF Study Assistant</h1>
    <p>
    Upload your study PDFs, ask questions, explore key points
    and prepare for exams.
    </p>
</div>
""", unsafe_allow_html=True)


# -------------------- Sidebar --------------------

with st.sidebar:

    st.header("⚙️ Settings")

    st.caption("Optional local AI mode")

    use_ollama = st.toggle(
        "Use Ollama for generated answers",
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

    st.divider()

    st.subheader("Your documents")

    if st.session_state.files:

        for f in st.session_state.files:
            st.write("📄 " + f)

    else:
        st.caption("No PDFs uploaded yet.")

    if st.button(
        "Clear documents and chat",
        use_container_width=True
    ):

        st.session_state.chunks = []
        st.session_state.vectorizer = None
        st.session_state.matrix = None
        st.session_state.files = []
        st.session_state.chat = []
        st.session_state.quiz = []
        st.session_state.summary = ""

        st.rerun()

    st.divider()

    st.caption(
        "Privacy: files are processed in this app session. "
        "Ollama sends retrieved text to your local Ollama server."
    )


# -------------------- Upload PDFs --------------------

st.subheader("1. Upload your PDF documents")

uploads = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button(
    "Process uploaded PDFs",
    type="primary",
    disabled=not uploads
):

    new_chunks = []
    names = []
    warnings = []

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

                new_chunks.extend(file_chunks)
                names.append(file.name)

            else:

                warnings.append(
                    f"{file.name}: no selectable text found. "
                    "It may be a scanned PDF."
                )

        except Exception as e:

            warnings.append(
                f"{file.name}: could not read PDF ({e})."
            )

        progress.progress(
            (idx + 1) / len(uploads)
        )

    if new_chunks:

        st.session_state.chunks = new_chunks
        st.session_state.files = names

        st.session_state.vectorizer, st.session_state.matrix = build_index(
            new_chunks
        )

        st.session_state.chat = []
        st.session_state.quiz = []
        st.session_state.summary = ""

        st.success(
            f"Processed {len(names)} PDF(s), "
            f"{len(new_chunks)} text chunks."
        )

    for warning in warnings:
        st.warning(warning)


# -------------------- Document Statistics --------------------

if st.session_state.chunks:

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "PDF documents",
        len(st.session_state.files)
    )

    c2.metric(
        "Text chunks",
        len(st.session_state.chunks)
    )

    c3.metric(
        "Indexed pages",
        len(set(
            (x["file"], x["page"])
            for x in st.session_state.chunks
        ))
    )

else:

    st.info(
        "Upload a PDF and click Process uploaded PDFs to begin."
    )


st.divider()


# -------------------- Main Tabs --------------------

tab_chat, tab_summary, tab_quiz, tab_about = st.tabs([
    "💬 Ask your PDF",
    "📝 Summary",
    "🧠 Practice Quiz",
    "ℹ️ About"
])


# -------------------- Ask Your PDF --------------------

with tab_chat:

    st.subheader("2. Ask questions about your documents")

    st.caption(
        "Ask questions from your uploaded PDFs. "
        "Answers are grounded in retrieved document content."
    )

    if st.session_state.ollama_enabled:

        st.success("AI answer generation is enabled.")

    else:

        st.warning(
            "Ollama is disabled. Enable it in the sidebar "
            "for conversational AI answers."
        )

    for item in st.session_state.chat:

        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.chat_input(
        "Ask anything from your uploaded PDF..."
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
                    "Searching your PDF and preparing the answer..."
                ):

                    matches = retrieve(
                        question,
                        top_k=6
                    )

                    if not matches:

                        answer = (
                            "I could not find relevant information "
                            "for this question in your uploaded PDFs. "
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
                                "Check whether Ollama is running."
                            )

                        except requests.exceptions.Timeout:

                            answer = grounded_answer(
                                question,
                                matches
                            )

                            st.error(
                                "Ollama took too long to respond. "
                                "Try again."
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

                        with st.expander("View PDF sources"):

                            for chunk, score in matches:

                                st.markdown(
                                    f"**{chunk['file']} — "
                                    f"Page {chunk['page']}**"
                                )

                                st.caption(
                                    f"Relevance: {score:.3f}"
                                )

                                st.write(chunk["text"])

            st.session_state.chat.append({
                "role": "assistant",
                "content": answer
            })


# -------------------- Summary --------------------

with tab_summary:

    st.subheader("Document key points")

    st.write(
        "Create a concise overview using important sentences "
        "from your uploaded PDFs."
    )

    if st.button(
        "Generate summary",
        disabled=not st.session_state.chunks
    ):

        with st.spinner("Preparing summary..."):

            st.session_state.summary = make_summary()

    if st.session_state.summary:

        st.markdown(st.session_state.summary)

        st.download_button(
            "Download summary",
            st.session_state.summary,
            file_name="pdf_summary.md"
        )


# -------------------- Practice Quiz --------------------

with tab_quiz:

    st.subheader("Practice from your documents")

    st.write(
        "Test your understanding with multiple-choice "
        "questions from your uploaded PDF."
    )

    if st.button(
        "Generate practice questions",
        disabled=not st.session_state.chunks
    ):

        with st.spinner("Creating new questions..."):

            st.session_state.quiz = generate_quiz()

    if st.session_state.quiz:

        for i, q in enumerate(
            st.session_state.quiz,
            1
        ):

            with st.expander(
                f"Question {i}",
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
                f"Source: {q['file']}, Page {q['page']}\n"
            )

        st.download_button(
            "Download Practice Questions",
            quiz_text,
            file_name="practice_questions.txt"
        )

    elif st.session_state.chunks:

        st.caption(
            "Click Generate practice questions to begin."
        )


# -------------------- About --------------------

with tab_about:

    st.subheader("About this project")

    st.markdown("""
**AI PDF Study Assistant** is a document-based study tool.

### Workflow

1. Upload PDF documents.
2. Extract text from PDF pages.
3. Divide text into smaller chunks.
4. Convert chunks into TF-IDF vectors.
5. Retrieve relevant passages for questions.
6. Generate summaries and practice questions.

### Technology Used

- Python
- Streamlit
- PyPDF
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Optional Ollama

### Limitations

- Scanned PDFs need OCR.
- Without Ollama, answers show relevant document passages.
- Practice questions use rule-based text extraction.
- Question quality depends on the PDF content.
- Always verify important information against the original PDF.
""")

st.markdown("---")

st.markdown(
    "<p class='small-muted'>AI PDF Study Assistant · Capstone prototype</p>",
    unsafe_allow_html=True
)
