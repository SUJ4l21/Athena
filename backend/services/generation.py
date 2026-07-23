from google import genai
from core.config import settings
from services.ingestion import collection
from services.gemini import gemini_client
from services.retrieval import production_retrieval_pipeline

def query_rag_system(user_query:str)->str:
    
    retrieved_chunks = production_retrieval_pipeline(user_query)
    
    if not retrieved_chunks:
        return "I don't have enough information in my database to answer that."
    
    context = "\n\n---\n\n".join(retrieved_chunks)
    
    prompt = f"""
    You are Athena, an expert AI assistant. 
    Use ONLY the following context to answer the user's question. 
    If the answer is not contained in the context, say "I don't know based on the provided documents."
    
    CONTEXT:
    {context}
    
    USER QUESTION:
    {user_query}
    """
    
    response = gemini_client.models.generate_content(
        model=settings.GENERATION_MODEL,
        contents=prompt
    )
    
    return response.text
    