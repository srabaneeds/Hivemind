
import os
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

app = FastAPI(
    title="HiveMind Document Assistant",
    description="An AI-powered Document Assistant",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory document database
vector_store = None

# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Welcome to HiveMind Document Assistant!",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global vector_store

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    try:
        reader = PdfReader(file.file)
        documents = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            if page_text.strip():
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "filename": file.filename,
                            "page": page_number
                        }
                    )
                )

        if not documents:
            raise HTTPException(400, "No readable text found.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        if vector_store is None:
            vector_store = FAISS.from_documents(
                chunks, embeddings
            )
        else:
            vector_store.add_documents(chunks)

        return {
            "message": "Document uploaded and indexed successfully!",
            "filename": file.filename,
            "total_pages": len(reader.pages),
            "total_chunks": len(chunks)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        file.file.close()


@app.post("/ask")
async def ask_question(data: Question):
    if vector_store is None:
        raise HTTPException(400, "Upload a document first.")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(500, "Gemini API key not configured.")

    try:
        relevant_docs = vector_store.similarity_search(
            data.question, k=4
        )

        context = "\n\n".join(
            doc.page_content for doc in relevant_docs
        )

        prompt = f"""
You are HiveMind, an AI Document Assistant.

Answer the user's question using ONLY the provided context.
If the answer is not available in the documents, clearly say so.
Do not invent information.

Context:
{context}

Question:
{data.question}

Provide a clear and helpful answer.
"""

        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=api_key
        )

        response = llm.invoke(prompt)

        references = [
            {
                "filename": doc.metadata["filename"],
                "page": doc.metadata["page"]
            }
            for doc in relevant_docs
        ]

        return {
            "question": data.question,
            "answer": response.content,
            "references": references
        }

    except Exception as e:
        raise HTTPException(500, str(e))
