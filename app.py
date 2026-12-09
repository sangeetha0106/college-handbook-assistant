
import streamlit as st
import fitz
import os
from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load API key
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini
if API_KEY:
    client = genai.Client(api_key=API_KEY)

# Page configuration
st.set_page_config(
    page_title="College Handbook AI",
    page_icon="📚",
    layout="centered"
)

# Website heading
st.title("📚 AI College Handbook Assistant")

st.write(
    "Upload your college handbook and ask questions "
    "about attendance, exams, internships and more."
)

# Store PDF information
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "history" not in st.session_state:
    st.session_state.history = []

# Function to extract PDF text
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

        # Split page text into smaller sections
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
                        "text": current_chunk,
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


# Function to search relevant PDF information
def search_pdf(question, chunks):

    documents = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(documents)

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        matrix
    ).flatten()

    # Select the four most relevant sections
    top_indices = scores.argsort()[-4:][::-1]

    results = []

    for index in top_indices:

        if scores[index] > 0:
            results.append({
                "text": chunks[index]["text"],
                "page": chunks[index]["page"]
            })

    return results


# Function to generate AI answer
def generate_answer(question, results):

    if not results:
        return "I could not find relevant information in the uploaded handbook.", []

    context = ""

    for result in results:
        context += (
            f"\n[Page {result['page']}]\n"
            f"{result['text']}\n"
        )

    prompt = f"""
    You are a college handbook assistant.

    Answer the student's question using ONLY the
    information provided in the handbook extracts.

    Rules:
    1. Do not invent information.
    2. If the answer is not available, clearly say so.
    3. Give a simple and understandable answer.
    4. Mention the relevant page numbers.
    5. Do not use outside knowledge.

    HANDBOOK INFORMATION:
    {context}

    STUDENT QUESTION:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    pages = sorted(set(
        result["page"] for result in results
    ))

    return response.text, pages


# PDF upload section
st.header("1. Upload your handbook")

uploaded_file = st.file_uploader(
    "Choose your college handbook PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Process Handbook"):

        with st.spinner("Reading your handbook..."):

            try:
                st.session_state.chunks = extract_pdf(
                    uploaded_file
                )

                st.session_state.history = []

                if st.session_state.chunks:
                    st.success(
                        f"PDF processed successfully! "
                        f"{len(st.session_state.chunks)} "
                        "sections extracted."
                    )
                else:
                    st.warning(
                        "No readable text found. "
                        "The PDF may be scanned."
                    )

            except Exception as error:
                st.error(f"PDF error: {error}")


# Question and answer section
st.header("2. Ask your question")

if st.session_state.chunks:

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

                answer, pages = generate_answer(
                    question,
                    results
                )

                st.session_state.history.append({
                    "question": question,
                    "answer": answer,
                    "pages": pages
                })

            except Exception as error:
                st.error(f"Something went wrong: {error}")

    # Display previous conversations
    for chat in st.session_state.history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])

            if chat["pages"]:
                st.caption(
                    "Source pages: "
                    + ", ".join(map(str, chat["pages"]))
                )

else:
    st.info(
        "Please upload and process a handbook "
        "before asking questions."
    )
