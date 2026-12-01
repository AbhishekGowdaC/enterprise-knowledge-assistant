from sqlalchemy.orm import Session
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from app.exceptions.custom_exceptions import DatabaseUnavailableError
from app.database.models import (
    User,
    Conversation,
    Message,
    Document,
)

def create_conversation(
    db: Session,
    title: str,
    user_id: int,
) -> Conversation:
    try:
        conversation = Conversation(
            title=title,
            user_id=user_id,
        )

        db.add(conversation)
        db.commit()
        db.refresh(conversation)

        return conversation

    except OperationalError as exc:
        db.rollback()

        raise DatabaseUnavailableError(
            "Failed to create conversation."
        ) from exc

    except Exception:
        db.rollback()
        raise


def get_conversation(
    db: Session,
    conversation_id: int,
    user_id: int,
) -> Conversation | None:
    try:
        statement = select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )

        return db.scalar(statement)

    except OperationalError as exc:
        raise DatabaseUnavailableError(
            "Failed to retrieve conversation."
        ) from exc

def create_message(
    db: Session,
    conversation_id: int,
    role: str,
    content: str,
) -> Message:
    try:
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )

        db.add(message)
        db.commit()
        db.refresh(message)

        return message

    except OperationalError as exc:
        db.rollback()

        raise DatabaseUnavailableError(
            "Failed to create message."
        ) from exc

    except Exception:
        db.rollback()
        raise
        


def create_exchange(
    db: Session,
    conversation_id: int,
    question: str,
    answer: str,
    citations: list[dict] | None = None,
    is_answerable: bool | None = None,
) -> tuple[Message, Message]:
    """
    Save a question and its answer in one transaction.

    Either both messages are stored or neither is, so a failure can never
    leave a question without an answer in the conversation.
    """
    try:
        user_message = Message(
            conversation_id=conversation_id,
            role="user",
            content=question,
        )
        assistant_message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            citations=citations,
            is_answerable=is_answerable,
        )

        db.add_all([user_message, assistant_message])
        db.commit()
        db.refresh(user_message)
        db.refresh(assistant_message)

        return user_message, assistant_message

    except OperationalError as exc:
        db.rollback()

        raise DatabaseUnavailableError(
            "Failed to save messages."
        ) from exc

    except Exception:
        db.rollback()
        raise


def get_recent_messages(
    db: Session,
    conversation_id: int,
    user_id: int,
    limit: int,
) -> list[Message]:
    """The last ``limit`` messages of a user's conversation, oldest first."""
    try:
        statement = (
            select(Message)
            .join(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        )

        return list(reversed(db.scalars(statement).all()))

    except OperationalError as exc:
        raise DatabaseUnavailableError(
            "Failed to retrieve messages."
        ) from exc


def get_messages(
    db: Session,
    conversation_id: int,
    user_id: int,
) -> list[Message]:
    try:
        statement = (
            select(Message)
            .join(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
            .order_by(
                Message.created_at.asc(),
                Message.id.asc()
            )
        )

        return list(db.scalars(statement).all())

    except OperationalError as exc:
        raise DatabaseUnavailableError(
            "Failed to retrieve messages."
        ) from exc


def get_conversations(
    db: Session,
    user_id: int,
) -> list[Conversation]:
    try:
        statement = (
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(
                Conversation.created_at.desc(),
                Conversation.id.desc()
            )
        )

        return list(db.scalars(statement).all())

    except OperationalError as exc:
        raise DatabaseUnavailableError(
            "Failed to retrieve conversations."
        ) from exc

    

def delete_conversation(
    db: Session,
    conversation_id: int,
    user_id: int,
) -> bool:
    try:
        conversation = get_conversation(
            db,
            conversation_id,
            user_id=user_id,
        )

        if conversation is None:
            return False

        db.delete(conversation)
        db.commit()

        return True

    except OperationalError as exc:
        db.rollback()

        raise DatabaseUnavailableError(
            "Failed to delete conversation."
        ) from exc

    except Exception:
        db.rollback()
        raise


def update_conversation_title(
    db: Session,
    conversation_id: int,
    new_title: str,
    user_id: int,
) -> Conversation | None:
    try:
        conversation = get_conversation(
            db,
            conversation_id,
            user_id=user_id,
        )

        if conversation is None:
            return None

        conversation.title = new_title

        db.commit()
        db.refresh(conversation)

        return conversation

    except OperationalError as exc:
        db.rollback()

        raise DatabaseUnavailableError(
            "Failed to update conversation title."
        ) from exc

    except Exception:
        db.rollback()
        raise

def get_user_by_email(
    db: Session,
    email: str,
) -> User | None:
    try:
        statement = select(User).where(User.email == email)
        return db.scalar(statement)

    except OperationalError as exc:
        raise DatabaseUnavailableError(
            "Failed to retrieve user."
        ) from exc


def create_user(
    db: Session,
    email: str,
    hashed_password: str,
) -> User:
    try:
        user = User(
            email=email,
            hashed_password=hashed_password,
        )

        db.add(user)
        db.commit()
        db.refresh(user)

        return user

    except OperationalError as exc:
        db.rollback()
        raise DatabaseUnavailableError(
            "Failed to create user."
        ) from exc

    except Exception:
        db.rollback()
        raise



def create_document(
    db: Session,
    filename: str,
    file_path: str,
    file_type: str,
    file_size: int,
    user_id: int,
    status: str = "uploaded",
) -> Document:
    try:
        document = Document(
            filename=filename,
            file_path=file_path,
            file_type=file_type,
            file_size=file_size,
            status=status,
            user_id=user_id,
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        return document

    except OperationalError as exc:
        db.rollback()

        raise DatabaseUnavailableError(
            "Failed to create document."
        ) from exc

    except Exception:
        db.rollback()
        raise

def get_documents_by_user(
    db: Session,
    user_id: int,
) -> list[Document]:
    """Retrieve all documents belonging to a user."""

    try:
        statement = (
            select(Document)
            .where(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
        )

        return list(db.scalars(statement).all())

    except OperationalError as exc:
        raise DatabaseUnavailableError(
            "Failed to retrieve documents."
        ) from exc


def get_document_by_id(
    db: Session,
    document_id: int,
    user_id: int,
) -> Document | None:
    """Retrieve a document only if it belongs to the user."""

    try:
        statement = select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )

        return db.scalar(statement)

    except OperationalError as exc:
        raise DatabaseUnavailableError(
            "Failed to retrieve document."
        ) from exc


def delete_document(
    db: Session,
    document: Document,
) -> None:
    """Delete a document metadata record."""

    try:
        db.delete(document)
        db.commit()

    except OperationalError as exc:
        db.rollback()

        raise DatabaseUnavailableError(
            "Failed to delete document."
        ) from exc

    except Exception:
        db.rollback()
        raise
