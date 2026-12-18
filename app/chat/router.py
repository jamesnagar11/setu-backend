from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_active_user
from app.auth.models import User
from app.db.session import get_db

from . import service
from .repositories import chats, messages
from .schemas.chat import ChatPage, ChatView, CreateChat, RenameChat
from .schemas.message import MessagePage

router = APIRouter(prefix="/chats", tags=["Chats"])
Owner = Annotated[User, Depends(get_current_active_user)]
DB = Annotated[AsyncSession, Depends(get_db)]
Limit = Annotated[int, Query(ge=1, le=100)]


@router.post("", response_model=ChatView, status_code=201)
async def create_chat(body: CreateChat, user: Owner, db: DB):
    return await service.create(db, user.id, body.title)


@router.get("", response_model=ChatPage)
async def list_chats(
    user: Owner,
    db: DB,
    limit: Limit = 20,
    cursor: Annotated[str | None, Query(max_length=100)] = None,
):
    return await chats.page(db, user.id, limit, cursor)


@router.get("/{chat_id}", response_model=ChatView)
async def open_chat(chat_id: UUID, user: Owner, db: DB):
    return await chats.owned(db, user.id, chat_id)


@router.get("/{chat_id}/messages", response_model=MessagePage)
async def history(
    chat_id: UUID,
    user: Owner,
    db: DB,
    limit: Limit = 50,
    cursor: Annotated[int | None, Query(gt=0, le=2147483647)] = None,
):
    return await messages.history(db, user.id, chat_id, limit, cursor)


@router.patch("/{chat_id}", response_model=ChatView)
async def rename_chat(chat_id: UUID, body: RenameChat, user: Owner, db: DB):
    return await service.rename(db, user.id, chat_id, body.title)


@router.delete("/{chat_id}", status_code=204)
async def delete_chat(chat_id: UUID, user: Owner, db: DB) -> None:
    await service.remove(db, user.id, chat_id)
