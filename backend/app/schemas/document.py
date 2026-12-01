
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    id: int
    filename: str
    file_type: str
    file_size: int
    status: str
    error_message: str | None = None
    user_id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)