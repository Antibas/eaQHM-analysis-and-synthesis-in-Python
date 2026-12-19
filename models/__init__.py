from typing import Any, Optional
from pydantic import BaseModel, Field
from fastapi import status

class Result(BaseModel):
    """
    The schema returned by the APIs and their internal function
    """
    status_code: Optional[int] = Field(status.HTTP_200_OK, title="Status Code", description="The result's status code.")
    message: Optional[str] = Field("", title="Message", description="The result's message.")
    error: Optional[str] = Field("", title="Error", description="The result's error message.")
    items: Optional[Any] = Field({}, title="Items", description="Any other data related to the result.")