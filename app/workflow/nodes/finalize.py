from langgraph.runtime import Runtime

from app.chat.models import TurnStatus
from app.chat.service import finish_turn

from ..state import Run, State


async def persist(run: Run, status: TurnStatus) -> bool:
    async with run.memory.sessions() as db:
        return await finish_turn(
            db,
            run.request.user_id,
            run.request.chat_id,
            run.turn_id,
            status,
            run.text,
            tuple(run.sources),
            workflow_context=run.workflow_context
            if status == TurnStatus.completed
            else None,
        )


async def finalize(state: State, runtime: Runtime[Run]) -> State:
    return {"completed": await persist(runtime.context, TurnStatus.completed)}
