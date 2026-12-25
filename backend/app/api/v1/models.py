from fastapi import APIRouter, Depends

from app.api.deps import CurrentAuth, get_current_auth
from app.modules.llm.factory import get_llm_service
from app.modules.llm.service import LLMService

router = APIRouter(prefix="/models", tags=["models"])


@router.get("")
async def models_status(
    _: CurrentAuth = Depends(get_current_auth),
    llm: LLMService = Depends(get_llm_service),
) -> dict:
    """Which model runtime is reachable and whether each configured role's model is installed."""
    return await llm.status()
