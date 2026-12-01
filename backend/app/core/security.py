
from pwdlib import PasswordHash

# Create Argon2 password hasher
password_hash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """
    Hash a plain-text password using Argon2.
    """
    return password_hash.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """
    Verify a plain-text password against its stored hash.
    """
    return password_hash.verify(
        plain_password,
        hashed_password,
    )


# Verified against when a login names an unknown email, so that case costs
# the same time as a wrong password and cannot be told apart by timing.
DUMMY_PASSWORD_HASH = password_hash.hash("dummy-password-for-timing-parity")
