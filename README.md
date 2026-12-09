
# 📚 AI-Powered College Handbook Assistant

An intelligent document question-answering application that helps students find information from college handbooks, examination regulations, and internship guidelines.

Upload PDF documents and ask questions in natural language. The application retrieves relevant information and generates answers with document names and page references.

## ✨ Features

- Multiple PDF document uploads
- Text extraction from PDF documents
- OCR support for scanned PDFs using Tesseract
- AI-powered question answering using Google Gemini
- Semantic search using document embeddings
- Source citations with document names and page numbers
- Expandable source content
- Original PDF download
- Interactive chat interface
- Chat history management
- Professional Streamlit dashboard

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| Google Gemini API | AI answer generation |
| Gemini Embeddings | Text embeddings |
| PyMuPDF | PDF text extraction |
| Tesseract OCR | Scanned document processing |
| Scikit-learn | Cosine similarity and semantic retrieval |

## 📂 Project Structure

college-handbook-assistant/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md

## ⚙️ Installation

### 1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### 2. Open the project folder

cd college-handbook-assistant

### 3. Create a virtual environment

python -m venv venv

### 4. Activate the environment

Windows:

venv\Scripts\activate

### 5. Install dependencies

pip install -r requirements.txt

### 6. Configure the Gemini API key

Create a `.env` file in the project folder:

GEMINI_API_KEY=your_gemini_api_key

Never upload your `.env` file to GitHub.

### 7. Install Tesseract OCR

Install Tesseract OCR and make sure it is available in your system PATH.

### 8. Run the application

streamlit run app.py

## 🔍 How It Works

1. The user uploads one or more PDF documents.
2. PyMuPDF extracts text from the documents.
3. Tesseract OCR processes scanned pages when necessary.
4. The extracted text is divided into smaller sections.
5. Gemini generates embeddings for the sections.
6. The user's question is converted into an embedding.
7. Cosine similarity identifies relevant document sections.
8. Gemini generates an answer using the retrieved content.
9. The application displays available source citations and page references.

## 🔐 API Configuration

This project requires a Google Gemini API key.

Store the key in a local `.env` file. For cloud deployment, configure it using the hosting platform's secrets management.

## 🚀 Future Improvements

- User authentication
- Persistent document storage
- Support for additional languages
- Improved citation verification
- Download answers as PDF
- More advanced document management

## 👩‍💻 Author

Developed as an academic portfolio project using Python, Streamlit, and Generative AI.
