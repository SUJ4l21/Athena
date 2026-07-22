import io
import uuid
import chromadb
from PyPDF2 import PdfReader
from google import genai
from core.config import settings
from services.gemini import gemini_client

chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
collection = chroma_client.get_or_create_collection(name="athena_documents")

def extract_text_from_pdf(file_bytes:bytes)->str:
    """Extract raw string text from the PDF bytes"""
    reader = PdfReader(io.BytesIO(file_bytes))
    text=""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text+=page_text+"\n"
    return text

def chunk_text(text:str,chunk_size:int=1000,overlap:int=200)->list[str]:
    """split text blindly by the character count includes a 
    overlap of 200 characters to prevent cutting the context"""
    chunks=[]
    start=0
    while start<len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start+=(chunk_size-overlap)
    return chunks

def embed_and_store(chunks:list[str],source_filename:str):
    """calls gemini to embed the chunks,then store them in vectro db"""
    if not chunks:
        return
    
    response = gemini_client.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=chunks
    )
    
    embeddings = response.embeddings
    
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{'source': source_filename,"chunk_index":i} for i in range(len(chunks))]
    
    
    vector_lists =[e.values for e in embeddings]
    
    collection.add(
        ids=ids,
        embeddings=vector_lists,
        documents=chunks,
        metadatas=metadatas
    )
    
    return {"message": f"sucessfully processed and stored {len(chunks)} chunks."}

