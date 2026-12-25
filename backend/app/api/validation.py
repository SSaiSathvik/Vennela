from typing import Annotated

from fastapi import Path, Query

UUID_PATTERN = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"

# Use as a path parameter type: `conversation_id: UUIDPath`
UUIDPath = Annotated[str, Path(pattern=UUID_PATTERN)]

from app.core.limits import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE  # noqa: E402


class Pagination:
    def __init__(
        self,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        self.limit = limit
        self.offset = offset
