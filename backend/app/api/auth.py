
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from app.database.connection import get_db
from app.database import crud
from app.core.security import (
    DUMMY_PASSWORD_HASH,
    hash_password,
    verify_password,
)
from app.core.rate_limit import FailureThrottle
from app.core.settings import LOGIN_MAX_FAILURES, LOGIN_WINDOW_SECONDS
from app.schemas.auth import UserCreate, UserResponse, UserLogin
from app.core.jwt import create_access_token
from fastapi import Depends
from app.core.dependencies import get_current_user
from app.database.models import User
router = APIRouter(
    prefix="/api/v1/auth",
    tags=["Authentication"],
)

login_throttle = FailureThrottle(
    max_failures=LOGIN_MAX_FAILURES,
    window_seconds=LOGIN_WINDOW_SECONDS,
)


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    user_data: UserCreate,
    db: Session = Depends(get_db),
):
    email = str(user_data.email).strip().lower()

    existing_user = crud.get_user_by_email(
        db=db,
        email=email,
    )

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered.",
        )

    # Hash the password before storing it
    hashed_password = hash_password(user_data.password)

    try:
        # Create the user in the database
        new_user = crud.create_user(
            db=db,
            email=email,
            hashed_password=hashed_password,
        )

        return new_user

    except IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered.",
        )



@router.post("/login")
def login_user(
    user_data: UserLogin,
    request: Request,
    db: Session = Depends(get_db),
):
    email = str(user_data.email).strip().lower()

    # Keyed by client and email, so one attacker cannot lock a victim out
    # from a different address.
    client_ip = request.client.host if request.client else "unknown"
    throttle_key = f"{client_ip}|{email}"

    wait_seconds = login_throttle.retry_after(throttle_key)

    if wait_seconds:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please try again later.",
            headers={"Retry-After": str(wait_seconds)},
        )

    user = crud.get_user_by_email(
        db=db,
        email=email,
    )

    if user is None:
        # Spend the same time as a real check so an unknown email cannot be
        # told apart from a wrong password.
        verify_password(user_data.password, DUMMY_PASSWORD_HASH)
        is_password_valid = False
    else:
        is_password_valid = verify_password(
            user_data.password,
            user.hashed_password,
        )

    if not is_password_valid:
        login_throttle.record_failure(throttle_key)

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    login_throttle.reset(throttle_key)

    access_token = create_access_token(
        user_id=user.id,
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
    }

@router.get("/me", response_model=UserResponse)
def get_me(
    current_user: User = Depends(get_current_user),
):
    return current_user