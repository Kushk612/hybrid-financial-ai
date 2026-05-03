# app/routes/query.py

from fastapi import APIRouter
from pydantic import BaseModel
from app.services.rag_service import query_index, generate_answer, smart_query

router = APIRouter()

class QueryRequest(BaseModel):
    question: str

@router.post("/query")
def query_ai(request: QueryRequest):
    
    # 🔹 1. Try structured logic first through dataframes
    logic_answer = smart_query(request.question)
    
    if logic_answer not in [None, "", "No matching data found"]:
        return {
                "question": request.question,
                "answer": logic_answer,
                "source": "dataframe"
            }

    # 🔹 2. Retrieve from FAISS
    retrieved = query_index(request.question)

    if not retrieved:
        return {
            "question": request.question,
            "answer": "No relevant data found. Please upload more data.",
            "sources": [], 
            "source": "None"
        }
        
    # 🔹 3. Generate answer via LLM
    answer = generate_answer(request.question, retrieved)
    return {
        "question": request.question,
        "answer": answer,
        "sources": retrieved,
        "source": "rag"
    }
