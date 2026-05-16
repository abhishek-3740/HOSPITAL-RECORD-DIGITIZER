from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os

from app.api.routes import router

app = FastAPI(title="Hospital Record Digitizer API")

# Allow Streamlit to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure necessary directories exist
os.makedirs("data/uploads", exist_ok=True)
os.makedirs("data/exports", exist_ok=True)
os.makedirs("data/debug", exist_ok=True)

app.include_router(router, prefix="/api/v1")