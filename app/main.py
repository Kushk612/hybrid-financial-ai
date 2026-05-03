# app/main.py

from fastapi import FastAPI
from app.routes import query, upload
from app.services.rag_service import load_index

app = FastAPI(title="Financial AI API")

app.include_router(query.router)
app.include_router(upload.router)

@app.get("/")
def root():
    return {"message": "Financial AI is running 🚀"}

@app.on_event("startup")
def startup_event():
    load_index()
    print("✅ FAISS index loaded successfully")