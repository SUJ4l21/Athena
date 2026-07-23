import json
from services.gemini import gemini_client
from core.config import settings
from google.genai import types

def generate_intelligent_queries(user_query:str)->dict:
    """
    Uses Gemini to generate expanded queries AND a HyDE document simultaneously.
    We enforce a JSON schema to ensure deterministic outputs.
    """
    
    prompt = f"""
    You are an AI research assistant. Your task is to help retrieve the best 
    documents from a vector database to answer the user's query.
    
    USER QUERY: {user_query}
    
    TASK 1 (Query Expansion):
    Write 3 alternative search queries. Use different vocabulary and perspectives.
    
    TASK 2 (HyDE - Hypothetical Document):
    Write a short, hypothetical paragraph that directly answers the user's query. 
    It doesn't matter if the facts are wrong; focus on using the tone, vocabulary, 
    and structure of a formal document that WOULD contain the answer.
    """
    
    response_schema = {
        "type": "object",
        "properties": {
            "expanded_queries": {
                "type": "array",
                "items": {"type": "string"}
            },
            "hypothetical_document": {"type": "string"}
        },
        "required": ["expanded_queries", "hypothetical_document"]
    }
    
    response = gemini_client.models.generate_content(
        model=settings.GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.7
        )
    )
    
    return json.loads(response.text)