from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import uvicorn
from core.config import settings
from services.ingestion import extract_and_chunk_pdf, embed_and_store_incremental
from services.generation import query_rag_system

app = FastAPI(title=settings.PROJECT_NAME)

class QueryRequests(BaseModel):
    query:str
    
@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """endpoint to ingest a PDF"""
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400,detail="Only PDF files are suported.")
    
    try:
        contents = await file.read()
        chunks = extract_and_chunk_pdf(contents,file.filename)
        result = embed_and_store_incremental(chunks)
        
        return {"status":"success","details":result}
    
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))
    
@app.post('/api/query')
async def ask_question(request:QueryRequests):
    """endpoint to ask a question to chatbot"""
    try:
        answer = query_rag_system(request.query)
        return {"answer":answer}
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))
    
if __name__ == "__main__":
    uvicorn.run("main:app",host="0.0.0.0",port=8000,reload=True)
    