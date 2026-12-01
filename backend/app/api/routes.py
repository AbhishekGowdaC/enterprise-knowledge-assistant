import logging

logger = logging.getLogger(__name__)
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database import crud
from app.core.settings import HISTORY_MESSAGES
from app.generation.answer import (
    ABSTENTION,
    condense_question,
    generate_answer,
)
from app.schemas.chat_request import ChatRequest
from app.schemas.rag_response import RAGResponse
from app.schemas.conversation import MessageResponse, ConversationResponse
from app.exceptions.custom_exceptions import (
    DatabaseUnavailableError,
    VectorDatabaseUnavailableError,
    LLMServiceUnavailableError,
)
from app.core.dependencies import get_current_user
from app.database.models import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Chat"])


@router.post("/chat", response_model=RAGResponse)
def chat(
    payload: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Answer a question using the enterprise RAG pipeline."""
    logger.info("Received a new chat request")
    try:
        retriever = request.app.state.retriever
        groq_client = request.app.state.groq_client

        # 1. Resolve the conversation (nothing is written yet)
        conversation = None
        history = []

        if payload.conversation_id is not None:
            conversation = crud.get_conversation(
                db,
                payload.conversation_id,
                user_id=current_user.id,
            )

            if conversation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )

            history = [
                {"role": message.role, "content": message.content}
                for message in crud.get_recent_messages(
                    db,
                    conversation.id,
                    user_id=current_user.id,
                    limit=HISTORY_MESSAGES,
                )
            ]

        # 2. Turn a follow-up ("what about contractors?") into a
        #    standalone question so retrieval has something to match.
        question = condense_question(payload.question, history, groq_client)

        # 3. Retrieve only what this user may see, then answer
        context_parts = retriever.retrieve_context(
            question,
            user_id=current_user.id,
        )

        logger.info(
            "Document retrieval completed. Retrieved %d chunks",
            len(context_parts),
        )

        if not context_parts:
            logger.info("No relevant context found. Returning abstention.")
            response = RAGResponse(
                answer=ABSTENTION,
                citations=[],
                is_answerable=False,
            )
        else:
            response = generate_answer(
                question,
                context_parts,
                groq_client,
                max_attempts=2,
                fallback_to_abstention=True,
            )
            logger.info("Answer generation completed successfully")

        # 4. Save the exchange only now that an answer exists, so a failure
        #    above never leaves an unanswered question in the history.
        if conversation is None:
            conversation = crud.create_conversation(
                db,
                title=payload.question[:100],
                user_id=current_user.id,
            )

        crud.create_exchange(
            db,
            conversation.id,
            question=payload.question,
            answer=response.answer,
            citations=[
                citation.model_dump() for citation in response.citations
            ],
            is_answerable=response.is_answerable,
        )

        return response.model_copy(
            update={"conversation_id": conversation.id}
        )

    except HTTPException:
        raise

    except DatabaseUnavailableError:
        raise

    except VectorDatabaseUnavailableError:
        raise

    except LLMServiceUnavailableError:
        raise

    except Exception as exc:
        logger.exception("RAG chat request failed")

        raise HTTPException(
            status_code=502,
            detail="The RAG service could not generate a response.",
        ) from exc


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageResponse],
)
def get_conversation_messages(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Retrieve messages for an authenticated user's conversation."""

    conversation = crud.get_conversation(
        db,
        conversation_id,
        user_id=current_user.id,
    )

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    return crud.get_messages(
    db,
    conversation_id,
    user_id=current_user.id,
)


@router.get(
    "/conversations",
    response_model=list[ConversationResponse],
)
def list_conversations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Retrieve authenticated user's conversations, newest first."""

    return crud.get_conversations(
        db,
        user_id=current_user.id,
    )




@router.delete("/conversations/{conversation_id}")
def remove_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete an authenticated user's conversation and its messages."""

    deleted = crud.delete_conversation(
        db,
        conversation_id,
        user_id=current_user.id,
    )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "message": "Conversation deleted successfully."
    }
