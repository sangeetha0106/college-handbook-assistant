

import streamlit as st
import pymupdf as fitz
import os

from dotenv import load_dotenv
from google import genai

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="College Handbook AI",
    page_icon="📚",
    layout="centered"
)


# ==========================================
# 2. GEMINI API CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error(
        "Gemini API key not found. "
        "Please check your .env file."
    )
    st.stop()

client = genai.Client(api_key=API_KEY)


# ==========================================
# 3. WEBSITE HEADING
# ==========================================

st.title("📚 AI College Handbook Assistant")

st.write(
    "Upload your college documents and ask questions "
    "about attendance, exams, internships and more."
)

st.caption(
    "Your AI assistant finds information from "
    "your uploaded PDF documents."
)


# ==========================================
# 4. SESSION STATE
# ==========================================

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "history" not in st.session_state:
    st.session_state.history = []

if "pdf_names" not in st.session_state:
    st.session_state.pdf_names = []


# ==========================================
# 5. EXTRACT TEXT FROM PDF
# ==========================================

def extract_pdf(pdf_file):

    pdf_bytes = pdf_file.getvalue()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    chunks = []

    try:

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

                    if current_chunk.strip():

                        chunks.append({
                            "text": current_chunk.strip(),
                            "page": page_number + 1,
                            "document": pdf_file.name
                        })

                    current_chunk = paragraph

                else:

                    current_chunk += " " + paragraph

            if current_chunk.strip():

                chunks.append({
                    "text": current_chunk.strip(),
                    "page": page_number + 1,
                    "document": pdf_file.name
                })

    finally:
        document.close()

    return chunks


# ==========================================
# 6. SEARCH RELEVANT PDF INFORMATION
# ==========================================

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

    try:

        matrix = vectorizer.fit_transform(documents)

        question_vector = vectorizer.transform(
            [question]
        )

        scores = cosine_similarity(
            question_vector,
            matrix
        ).flatten()

    except ValueError:
        return []

    # Get the four most relevant sections

    top_indices = scores.argsort()[-4:][::-1]

    results = []

    for index in top_indices:

        if scores[index] > 0:

            results.append({
                "text": chunks[index]["text"],
                "page": chunks[index]["page"],
                "document": chunks[index]["document"]
            })

    return results


# ==========================================
# 7. GENERATE ANSWER USING GEMINI
# ==========================================

def generate_answer(question, results):

    if not results:

        return (
            "I could not find this information "
            "in your uploaded documents."
        )

    context = ""

    for result in results:

        context += (
            f"\nDOCUMENT: {result['document']}\n"
            f"PAGE NUMBER: {result['page']}\n"
            f"CONTENT: {result['text']}\n"
        )

    prompt = f"""
    You are an accurate college handbook assistant.

    Answer the student's question using ONLY
    the information provided in the document extracts.

    IMPORTANT RULES:

    1. Never invent information.
    2. Never use outside knowledge.
    3. If the answer is unavailable, say:
       "This information was not found in the uploaded documents."
    4. Give simple and clear answers.
    5. Include the document name and page number
       when citing information.
    6. Only cite documents and pages provided
       in the extracts.
    7. If information is incomplete, explain that.
    8. Do not guess dates, percentages or rules.
    9. If multiple documents provide relevant
       information, explain the information from
       each document separately.

    DOCUMENT EXTRACTS:

    {context}

    STUDENT QUESTION:

    {question}

    Provide a clear answer with source references.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not response.text:
        return "Gemini did not return an answer. Please try again."

    return response.text


# ==========================================
# 8. MULTIPLE PDF UPLOAD SECTION
# ==========================================

st.header("1. Upload your documents")

uploaded_files = st.file_uploader(
    "Choose your college PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    st.write(
        f"Selected documents: {len(uploaded_files)}"
    )

    with st.expander("View selected documents"):

        for file in uploaded_files:

            st.write("📄", file.name)


    if st.button(
        "Process All Documents",
        type="primary"
    ):

        all_chunks = []
        successful_files = []

        with st.spinner("Reading all documents..."):

            for uploaded_file in uploaded_files:

                try:

                    extracted_chunks = extract_pdf(
                        uploaded_file
                    )

                    if extracted_chunks:

                        all_chunks.extend(
                            extracted_chunks
                        )

                        successful_files.append(
                            uploaded_file.name
                        )

                    else:

                        st.warning(
                            f"No readable text found in "
                            f"{uploaded_file.name}. "
                            "It may be a scanned PDF."
                        )

                except Exception as error:

                    st.error(
                        f"Could not process "
                        f"{uploaded_file.name}: {error}"
                    )

        # Save extracted information

        st.session_state.chunks = all_chunks

        st.session_state.pdf_names = successful_files

        st.session_state.history = []

        if all_chunks:

            st.success(
                f"Successfully processed "
                f"{len(successful_files)} documents!"
            )

            st.info(
                f"Total sections extracted: {len(all_chunks)}"
            )

        else:

            st.warning(
                "No readable text was extracted. "
                "Please check your PDF documents."
            )


# ==========================================
# 9. DISPLAY PROCESSED DOCUMENTS
# ==========================================

if st.session_state.chunks:

    st.divider()

    st.success("Your documents are ready!")

    with st.expander("📚 View uploaded documents"):

        for name in st.session_state.pdf_names:

            st.write("📄", name)

    st.write(
        f"Total extracted sections: "
        f"{len(st.session_state.chunks)}"
    )


# ==========================================
# 10. QUESTION AND ANSWER SECTION
# ==========================================

st.header("2. Ask your question")


if st.session_state.chunks:

    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        with st.spinner("Searching documents and generating answer..."):

            try:

                # Search all uploaded PDFs

                results = search_pdf(
                    question,
                    st.session_state.chunks
                )

                # Generate Gemini answer

                answer = generate_answer(
                    question,
                    results
                )

                # Save conversation

                st.session_state.history.append({

                    "question": question,

                    "answer": answer,

                    "sources": results

                })

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )


    # ==========================================
    # 11. DISPLAY CHAT HISTORY
    # ==========================================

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
                            f"**Document:** {source['document']}"
                        )

                        st.markdown(
                            f"**Page:** {source['page']}"
                        )

                        st.write(source["text"])

                        st.divider()


    # ==========================================
    # 12. CLEAR CHAT
    # ==========================================

    if st.button("Clear Chat"):

        st.session_state.history = []

        st.rerun()


else:

    st.info(
        "Please upload and process your PDF documents "
        "before asking questions."
    )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Powered College Handbook Assistant | "
    "Built using Python, Streamlit and Gemini API"
)
