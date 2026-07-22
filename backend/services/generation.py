from google import genai
from core.config import settings
from services.ingestion import collection
from services.gemini import gemini_client

def query_rag_system(user_query:str)->str:
    """1. Embeds the user query.
    2. Searches ChromaDB for the Top 3 most similar chunks.
    3. injects those chunks into a prompt for Gemini."""
    
    query_embedding_response = gemini_client.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=user_query
    )
    query_vector = query_embedding_response.embeddings[0].values
    
    
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=3
    )
    
    retrieved_chunks = results['documents'][0] if results['documents'] else []
    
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
    