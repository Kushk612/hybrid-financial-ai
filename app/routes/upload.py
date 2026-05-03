from fastapi import APIRouter, UploadFile, File
from app.utils.file_handler import extract_text_from_file
import os
from app.services.rag_service import add_to_index, save_index

router = APIRouter()

@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
  content = await file.read()

  extracted_text = extract_text_from_file(file.filename, content)
  
  chunks_added = add_to_index(extracted_text)
  save_index()

  os.makedirs("data", exist_ok=True)
  safe_filename = os.path.basename(file.filename)
  save_path = f"data/{safe_filename}.txt"

  with open(save_path, "w", encoding="utf-8") as f:
    
    if hasattr(extracted_text, "to_string"):
      f.write(extracted_text.to_string())
    else:
      f.write(extracted_text)
        
  return {
    "filename": file.filename,
    "message": "File processed successfully",
    "chunks_added": int(chunks_added),   # 👈 important
    "preview": extracted_text.head().to_dict(orient="records")
  }