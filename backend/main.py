from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import uvicorn
from core.config import settings
from services.ingestion import extract_and_chunk_pdf, embed_and_store_incremental
from services.generation import query_rag_system
from agents.research_agent import app as agent_app
from langchain_core.messages import HumanMessage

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
    
@app.post('/api/agent_query')
async def ask_question(request:QueryRequests):
    """endpoint to ask a question to chatbot"""
    inputs = {"messages": [HumanMessage(content=request.query)],
              "current_query":request.query,
              "search_count": 0,          
              "retrieved_context": ""
              }
    
    final_state = None
    for output in agent_app.stream(inputs):
        for key, value in output.items():
            print(f"Finished node: {key}")
        final_state = value
        
    if final_state and "final_response" in final_state:
        return {"answer": final_state["final_response"]}
    else:
        return {"answer": "Error: Agent failed to generate a final response.", "debug_state": final_state}
    
if __name__ == "__main__":
    uvicorn.run("main:app",host="0.0.0.0",port=8000,reload=True)
    