
import streamlit as st
import pymupdf as fitz
import os

from dotenv import load_dotenv
from google import genai

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------
# 1. LOAD GEMINI API KEY
# --------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)


# --------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="College Handbook AI",
    page_icon="📚",
    layout="centered"
)


# --------------------------------
# 3. WEBSITE HEADING
# --------------------------------

st.title("📚 AI College Handbook Assistant")

st.write(
    "Upload your college handbook and ask questions "
    "about attendance, exams, internships and more."
)


# --------------------------------
# 4. SESSION STATE
# --------------------------------

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "history" not in st.session_state:
    st.session_state.history = []

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# --------------------------------
# 5. EXTRACT TEXT FROM PDF
# --------------------------------

def extract_pdf(pdf_file):

    document = fitz.open(
        stream=pdf_file.read(),
        filetype="pdf"
    )

    chunks = []

    for page_number, page in enumerate(document):

        text = page.get_text("text")

        if not text.strip():
            continue

        paragraphs = [
            p.strip()
            for p in text.split("\n")
            if p.strip()
        ]

        current_chunk = ""

        for paragraph in paragraphs:

            if len(current_chunk) + len(paragraph) > 1000:

                if current_chunk:
                    chunks.append({
                        "text": current_chunk.strip(),
                        "page": page_number + 1
                    })

                current_chunk = paragraph

            else:
                current_chunk += " " + paragraph

        if current_chunk.strip():

            chunks.append({
                "text": current_chunk.strip(),
                "page": page_number + 1
            })

    document.close()

    return chunks


# --------------------------------
# 6. SEARCH RELEVANT PDF CONTENT
# --------------------------------

def search_pdf(question, chunks):

    if not chunks:
        return []

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(documents)

    question_vector = vectorizer.transform(
        [question]
    )

    scores = cosine_similarity(
        question_vector,
        matrix
    ).flatten()

    top_indices = scores.argsort()[-4:][::-1]

    results = []

    for index in top_indices:

        if scores[index] > 0:

            results.append({
                "text": chunks[index]["text"],
                "page": chunks[index]["page"]
            })

    return results


# --------------------------------
# 7. GENERATE AI ANSWER USING GEMINI
# --------------------------------

def generate_answer(question, results):

    if not results:

        return (
            "I could not find this information "
            "in your uploaded handbook."
        )

    context = ""

    for result in results:

        context += (
            f"\n[PAGE NUMBER: {result['page']}]\n"
            f"{result['text']}\n"
        )

    prompt = f"""
    You are an accurate college handbook assistant.

    Answer the student's question using ONLY
    the information provided in the handbook extracts.

    IMPORTANT RULES:

    1. Never invent information.
    2. Never use outside knowledge.
    3. If the answer is unavailable, say:
       "This information was not found in the handbook."
    4. Give simple and clear answers.
    5. Include page citations like [Page 12].
    6. Cite only pages that directly support the answer.
    7. If information is incomplete, explain that.
    8. Do not guess dates, percentages or rules.

    HANDBOOK EXTRACTS:

    {context}

    STUDENT QUESTION:

    {question}

    Write the answer with relevant page citations.
    """

    response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

    return response.text


# --------------------------------
# 8. PDF UPLOAD SECTION
# --------------------------------

st.header("1. Upload your handbook")

uploaded_file = st.file_uploader(
    "Choose your college handbook PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Process Handbook"):

        with st.spinner("Reading your handbook..."):

            try:

                chunks = extract_pdf(uploaded_file)

                st.session_state.chunks = chunks
                st.session_state.history = []
                st.session_state.pdf_name = uploaded_file.name

                if chunks:

                    st.success(
                        f"PDF processed successfully! "
                        f"{len(chunks)} sections extracted."
                    )

                else:

                    st.warning(
                        "No readable text found. "
                        "The PDF may be scanned."
                    )

            except Exception as error:

                st.error(
                    f"PDF processing error: {error}"
                )


# --------------------------------
# 9. QUESTION AND ANSWER SECTION
# --------------------------------

st.header("2. Ask your question")

if st.session_state.chunks:

    st.success(
        f"Active handbook: {st.session_state.pdf_name}"
    )

    question = st.chat_input(
        "Ask something about your handbook..."
    )

    if question:

        with st.spinner("Finding your answer..."):

            try:

                results = search_pdf(
                    question,
                    st.session_state.chunks
                )

                answer = generate_answer(
                    question,
                    results
                )

                st.session_state.history.append({

                    "question": question,

                    "answer": answer,

                    "sources": results

                })

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )


    # --------------------------------
    # 10. DISPLAY CHAT HISTORY
    # --------------------------------

    for chat in st.session_state.history:

        with st.chat_message("user"):

            st.write(chat["question"])


        with st.chat_message("assistant"):

            st.markdown(chat["answer"])

            if chat["sources"]:

                with st.expander(
                    "📖 View handbook sources"
                ):

                    for source in chat["sources"]:

                        st.markdown(
                            f"**Page {source['page']}**"
                        )

                        st.write(source["text"])

                        st.divider()


    # --------------------------------
    # 11. CLEAR CHAT
    # --------------------------------

    if st.button("Clear Chat"):

        st.session_state.history = []

        st.rerun()


else:

    st.info(
        "Please upload and process a handbook "
        "before asking questions."
    )
