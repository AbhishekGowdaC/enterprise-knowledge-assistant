import os
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from sqlalchemy import text
from app.database.connection import engine
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from app.core.logging_config import configure_logging
from fastapi import FastAPI, Request
from app.exceptions.custom_exceptions import (
    DatabaseUnavailableError,
    VectorDatabaseUnavailableError,
    LLMServiceUnavailableError,
    LLMConfigurationError,
)
from app.database.base import Base
from app.database import User, Conversation, Message
from app.database.migrations import apply_light_migrations
from app.api.auth import router as auth_router
from fastapi.middleware.cors import CORSMiddleware
from app.exceptions.handlers import (
    database_exception_handler,
    vector_database_exception_handler,
    llm_exception_handler,
    llm_configuration_exception_handler,

)

from app.core.settings import (
    CORS_ORIGINS,
    EMBEDDING_MODEL,
    MIN_SIMILARITY,
    QDRANT_API_KEY,
    QDRANT_URL,
)
from app.generation.answer import (
    GROQ_API_KEY,
    MODEL_NAME,
    RETRIEVAL_MODE,
)
from app.ingestion.qdrant_indexer import ensure_collection

from app.retrieval.router import RetrievalRouter
from app.api.routes import router as chat_router
from app.api.documents import router as documents_router

def initialize_database():
    Base.metadata.create_all(bind=engine)
    added = apply_light_migrations(engine)
    if added:
        print(f"Database upgraded: added {', '.join(added)}.")
    print("Database tables initialized successfully.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    initialize_database()
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing from the project-root .env file.")

    if not MODEL_NAME:
        raise RuntimeError("GROQ_MODEL is missing from the project-root .env file.")

    qdrant = None
    groq_client = None

    try:
        print("Loading embedding model")
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        print("Connecting to Qdrant...")
        qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

        try:
            # Creates the collection and its payload indexes on first run.
            ensure_collection(qdrant)
        except ValueError:
            # The collection exists but with the wrong vector settings.
            # Starting anyway would corrupt results, so fail loudly.
            raise
        except Exception as exc:
            # Qdrant may still be starting. The app can serve requests and
            # /ready will report the problem; indexing retries on first use.
            print(f"Warning: could not prepare the Qdrant collection: {exc}")

        print("Initializing Groq client...")
        groq_client = Groq(api_key=GROQ_API_KEY)

        print(f"Initializing {RETRIEVAL_MODE.upper()} retrieval...")
        retriever = RetrievalRouter(
            embedding_model=embedding_model,
            qdrant=qdrant,
            mode=RETRIEVAL_MODE,
            top_k=5,
            min_similarity=MIN_SIMILARITY,
        )

        app.state.embedding_model = embedding_model
        app.state.qdrant = qdrant
        app.state.groq_client = groq_client
        app.state.retriever = retriever

        print("RAG resources initialized successfully.")

        yield

    finally:
        if qdrant is not None:
            qdrant.close()

        if groq_client is not None:
            groq_client.close()

        print("RAG resources closed.")
configure_logging()

app = FastAPI(
    title="Enterprise Knowledge Assistant API",
    description="Document-grounded question answering using RAG.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_exception_handler(
    DatabaseUnavailableError,
    database_exception_handler,
)

app.add_exception_handler(
    VectorDatabaseUnavailableError,
    vector_database_exception_handler,
)

app.add_exception_handler(
    LLMServiceUnavailableError,
    llm_exception_handler,
)
app.add_exception_handler(
    LLMConfigurationError,
    llm_configuration_exception_handler,
)

app.include_router(chat_router)
app.include_router(documents_router)
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.get("/ready")
def readiness_check(request: Request):
    database_status = "connected"
    vector_database_status = "connected"

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:
        database_status = "unavailable"

    try:
        qdrant = request.app.state.qdrant
        qdrant.get_collections()
    except Exception:
        vector_database_status = "unavailable"

    is_ready = (
        database_status == "connected"
        and vector_database_status == "connected"
    )

    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={
            "status": "ready" if is_ready else "not ready",
            "database": database_status,
            "vector_database": vector_database_status,
        },
    )