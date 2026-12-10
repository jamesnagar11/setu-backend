from fastapi import APIRouter

from app.auth.router import router as auth_router

api_router = APIRouter()

# Register feature module routers under API v1 here.
api_router.include_router(auth_router)
