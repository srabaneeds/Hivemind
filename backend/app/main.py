
import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader

from sqlalchemy import create_engine, text

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END


# -------------------------------
# ENVIRONMENT CONFIGURATION
# -------------------------------

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from the .env file.")

# PostgreSQL connection
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


# -------------------------------
# FASTAPI INITIALIZATION
# -------------------------------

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


# -------------------------------
# POSTGRESQL DATABASE
# -------------------------------

def create_metadata_table():

    with engine.begin() as connection:

        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS documents (
                id BIGSERIAL PRIMARY KEY,
                filename VARCHAR(500) NOT NULL,
                uploaded_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                total_pages INTEGER NOT NULL,
                total_chunks INTEGER NOT NULL
            );
        """))

    print("PostgreSQL documents table ready.")


def save_document_metadata(filename, total_pages, total_chunks):

    with engine.begin() as connection:

        result = connection.execute(
            text("""
                INSERT INTO documents
                (filename, total_pages, total_chunks)
                VALUES (:filename, :total_pages, :total_chunks)
                RETURNING id;
            """),
            {
                "filename": filename,
                "total_pages": total_pages,
                "total_chunks": total_chunks
            }
        )

        document_id = result.scalar_one()

    print(f"Document metadata saved. ID: {document_id}")

    return document_id


# -------------------------------
# EMBEDDINGS AND FAISS
# -------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = None


def load_vector_store():
    global vector_store

    if (VECTOR_STORE_DIR / "index.faiss").exists():

        try:
            vector_store = FAISS.load_local(
                str(VECTOR_STORE_DIR),
                embeddings,
                allow_dangerous_deserialization=True
            )

            print("Existing FAISS index loaded successfully.")

        except Exception as e:
            vector_store = None
            print(f"Could not load existing index: {e}")

    else:
        print("No existing FAISS index found. A new one will be created.")


def save_vector_store():

    if vector_store is not None:

        VECTOR_STORE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        vector_store.save_local(str(VECTOR_STORE_DIR))

        print("FAISS index saved successfully.")


# -------------------------------
# APPLICATION STARTUP
# -------------------------------

@app.on_event("startup")
def startup_event():

    create_metadata_table()
    load_vector_store()

    print("HiveMind startup completed successfully.")


# -------------------------------
# REQUEST MODELS
# -------------------------------

class Question(BaseModel):
    question: str


# -------------------------------
# LANGGRAPH WORKFLOW
# -------------------------------

class GraphState(TypedDict, total=False):
    question: str
    relevant_docs: list
    context: str
    answer: str
    references: list


# Node 1: Retrieve relevant documents
def retrieve_documents(state: GraphState):

    print("LangGraph: Retrieving relevant documents...")

    relevant_docs = vector_store.similarity_search(
        state["question"],
        k=4
    )

    context = "\n\n".join(
        doc.page_content for doc in relevant_docs
    )

    references = [
        {
            "filename": doc.metadata["filename"],
            "page": doc.metadata["page"]
        }
        for doc in relevant_docs
    ]

    return {
        "relevant_docs": relevant_docs,
        "context": context,
        "references": references
    }


# Node 2: Generate an answer using Gemini
def generate_answer(state: GraphState):

    print("LangGraph: Generating answer using Gemini...")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not configured.")

    prompt = f"""
You are HiveMind, an AI Document Assistant.

Answer the user's question using ONLY the provided context.
If the answer is not available in the documents, clearly say so.
Do not invent information.

Context:
{state["context"]}

Question:
{state["question"]}

Provide a clear and helpful answer.
"""

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key
    )

    response = llm.invoke(prompt)

    answer_text = response.content

    if isinstance(answer_text, list):

        parts = []

        for part in answer_text:

            if isinstance(part, dict):
                parts.append(part.get("text", str(part)))

            elif hasattr(part, "text"):
                parts.append(part.text)

            else:
                parts.append(str(part))

        answer_text = "\n".join(parts)

    elif isinstance(answer_text, dict):

        answer_text = answer_text.get(
            "text",
            str(answer_text)
        )

    elif hasattr(answer_text, "text"):

        answer_text = answer_text.text

    else:

        answer_text = str(answer_text)

    return {
        "answer": answer_text
    }


# Build LangGraph workflow
workflow = StateGraph(GraphState)

workflow.add_node("retrieve_documents", retrieve_documents)
workflow.add_node("generate_answer", generate_answer)

workflow.add_edge(START, "retrieve_documents")
workflow.add_edge("retrieve_documents", "generate_answer")
workflow.add_edge("generate_answer", END)

question_graph = workflow.compile()

print("LangGraph workflow initialized successfully.")


# -------------------------------
# API ROUTES
# -------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to HiveMind Document Assistant!",
        "status": "running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# -------------------------------
# PDF UPLOAD
# -------------------------------

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    global vector_store

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    try:

        reader = PdfReader(file.file)

        documents = []

        # Extract text from PDF pages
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

            raise HTTPException(
                status_code=400,
                detail="No readable text found in the PDF."
            )

        # Split extracted text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        # Create or update FAISS index
        if vector_store is None:

            vector_store = FAISS.from_documents(
                chunks,
                embeddings
            )

        else:

            vector_store.add_documents(chunks)

        # Save FAISS index
        save_vector_store()

        # Save document metadata in PostgreSQL
        document_id = save_document_metadata(
            filename=file.filename,
            total_pages=len(reader.pages),
            total_chunks=len(chunks)
        )

        return {
            "message": "Document uploaded and indexed successfully!",
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": len(reader.pages),
            "total_chunks": len(chunks)
        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        file.file.close()


# -------------------------------
# ASK QUESTIONS USING LANGGRAPH
# -------------------------------

@app.post("/ask")
async def ask_question(data: Question):

    if vector_store is None:

        raise HTTPException(
            status_code=400,
            detail="Upload a document first."
        )

    try:

        print("Starting LangGraph question-answering workflow...")

        result = question_graph.invoke({
            "question": data.question
        })

        print("LangGraph workflow completed successfully.")

        return {
            "question": data.question,
            "answer": result["answer"],
            "references": result["references"]
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# -------------------------------
# VIEW UPLOADED DOCUMENT RECORDS
# -------------------------------

@app.get("/documents")
def get_documents():

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text("""
                    SELECT id, filename, uploaded_at,
                           total_pages, total_chunks
                    FROM documents
                    ORDER BY uploaded_at DESC;
                """)
            )

            documents = [
                {
                    "id": row.id,
                    "filename": row.filename,
                    "uploaded_at": row.uploaded_at.isoformat()
                    if row.uploaded_at else None,
                    "total_pages": row.total_pages,
                    "total_chunks": row.total_chunks
                }
                for row in result
            ]

        return {
            "documents": documents
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
