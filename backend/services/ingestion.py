import hashlib,fitz,time
from typing import Any
import chromadb
from PyPDF2 import PdfReader
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.config import settings
from services.gemini import gemini_client

chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
collection = chroma_client.get_or_create_collection(name="athena_documents")

def generate_chunk_id(text:str,source: str,page_num:int)->str:
    """
    Generates a deterministic SHA-256 hash for a chunk.
    This guarantees that identical text from the same page of the same source
    will always yield the same ID, preventing duplicate database entries."""
    
    hash_input = f"{source}-{page_num}-{text}".encode('utf-8')
    return hashlib.sha256(hash_input).hexdigest()

def extract_and_chunk_pdf(file_bytes:bytes,source_filename:str)->list[dict[str,Any]]:
    """Extracts text page-by-page, attaching metadata, and applies Recursive Chunking."""
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size =1000,
        chunk_overlap=200,
        separators=["\n\n","\n",". "," ",""]
    )
    
    doc = fitz.open(stream=file_bytes,filetype='pdf')
    processed_chunks=[]
    
    for page_num in range(len(doc)):
        page_text = doc[page_num].get_text()
        if not page_text.strip():
            continue
        
        page_chunks = text_splitter.split_text(page_text)
        
        for chunk in page_chunks:
            chunk_id = generate_chunk_id(chunk,source_filename,page_num)
            processed_chunks.append({
                "id":chunk_id,
                "text":chunk,
                "metadata":{
                    "source":source_filename,
                    "page":page_num+1
                }
            })
    
    return processed_chunks

def embed_and_store_incremental(chunks:list[dict[str,Any]]):
    """Checks for existing chunks, embeds only the new ones, and stores them."""
    if not chunks:
        return {"status":"skipped","message":"no text extracted"}
    
    existing_ids = collection.get(ids=[c["id"] for c in chunks])["ids"]
    existing_id_set = set(existing_ids)
    
    new_chunks = [c for c in chunks if c["id"] not in existing_id_set]
    
    if not new_chunks:
        return {"status":"skipped","message":"all chunks already exist in dataset"}
    
    print(len(new_chunks))
    
    batch_size = settings.EMBEDDING_BATCH_SIZE
    vector_lists = []
    texts_to_embed = [c["text"] for c in new_chunks]
    
    for i in range(0,len(texts_to_embed),batch_size):
        batch = texts_to_embed[i:i + batch_size]
        
    
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = gemini_client.models.embed_content(
                    model=settings.EMBEDDING_MODEL,
                    contents=batch
                )
                
                # Append the vectors from this batch to our master list
                vector_lists.extend([e.values for e in response.embeddings])
                
                print(f"Successfully embedded batch {i//batch_size + 1}.")
                
                # Sleep briefly to respect the Free Tier RPM (Requests Per Minute)
                time.sleep(3) 
                break # Break out of the retry loop on success
                
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    wait_time = 15 * (attempt + 1) # Exponential-ish backoff: 15s, 30s, 45s
                    print(f"Rate limited! Waiting {wait_time} seconds before retrying...")
                    time.sleep(wait_time)
                else:
                    raise e 
    

    collection.add(
        ids=[c['id'] for c in new_chunks],
        embeddings=vector_lists,
        documents=texts_to_embed,
        metadatas=[c['metadata'] for c in new_chunks]
    )
    
    return {"status":"success","message": f"sucessfully processed and stored {len(chunks)} chunks."}

