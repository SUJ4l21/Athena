import json
from google.genai import types
from rank_bm25 import BM25Okapi
from core.config import settings
from services.ingestion import collection
from services.gemini import gemini_client
from services.query_intelligence import generate_intelligent_queries


    
def get_all_documents():
    """Fetch all documents from chroma to build the BM25 index."""
    all_data = collection.get()
    return all_data['ids'],all_data['documents']

def reciprocal_rank_fusion_multi(results_lists: list[list[dict]], k: int = 60) -> list[str]:
    """
    Generalized RRF that accepts ANY number of ranked lists 
    (from multiple vector searches AND multiple BM25 searches).
    Each item in results_lists is a list of {"id": str, "text": str}.
    """
    rrf_scores = {}
    chunk_map = {}
    
    for ranked_list in results_lists:
        for rank, doc in enumerate(ranked_list):
            doc_id = doc["id"]
            chunk_map[doc_id] = doc["text"]
          
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank + 1))
            
    
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    return [chunk_map[doc_id] for doc_id in sorted_ids]

def advanced_hybrid_search(user_query: str, top_n: int) -> list[str]:
    """
    Complete Level 3 + Level 4 Pipeline:
    Query Expansion/HyDE -> Parallel Dense + Sparse Searches -> Multi-List RRF
    """
    # Query Intelligence (multi query & HyDE)
    intelligence = generate_intelligent_queries(user_query)
    
    text_queries = [user_query] + intelligence["expanded_queries"]
    all_embeddings_input = text_queries + [intelligence["hypothetical_document"]]
    
    candidate_lists = []
    
    #DENSE RETRIEVAL
    embeddings_response = gemini_client.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=all_embeddings_input
    )
    search_vectors = [e.values for e in embeddings_response.embeddings]
    
    vector_results = collection.query(
        query_embeddings=search_vectors,
        n_results=10
    )
    
    
    for i in range(len(search_vectors)):
        query_dense_list = [
            {"id": vector_results['ids'][i][j], "text": vector_results['documents'][i][j]}
            for j in range(len(vector_results['ids'][i]))
        ]
        candidate_lists.append(query_dense_list)
        
    #SPARSE RETRIEVAL
    doc_ids, doc_texts = get_all_documents()
    if doc_texts:
        tokenized_corpus = [doc.lower().split(" ") for doc in doc_texts]
        bm25 = BM25Okapi(tokenized_corpus)
        
        for q_text in text_queries:
            tokenized_query = q_text.lower().split(" ")
            doc_scores = bm25.get_scores(tokenized_query)
            
            scored_docs = list(zip(doc_ids, doc_texts, doc_scores))
            scored_docs.sort(key=lambda x: x[2], reverse=True)
            
            query_sparse_list = [
                {"id": doc[0], "text": doc[1]}
                for doc in scored_docs[:10]
            ]
            candidate_lists.append(query_sparse_list)

    fused_candidates = reciprocal_rank_fusion_multi(candidate_lists)
    
    return fused_candidates[:top_n]

def gemini_rerank_candidates(user_query: str, candidate_chunks: list[str], top_k: int = 3) -> list[str]:
    """
    Uses Gemini 1.5 Flash to evaluate all candidate chunks simultaneously 
    and select the absolute best ones via structured JSON output.
    """
    if not candidate_chunks:
        return []
    if len(candidate_chunks) <= top_k:
        return candidate_chunks
    chunks_text = ""
    for i, chunk in enumerate(candidate_chunks):
        chunks_text += f"\n--- Chunk Index {i} ---\n{chunk}\n"

    prompt = f"""
    You are an expert relevance ranking engine. 
    Your task is to analyze a user query and a list of candidate text chunks.
    Select the top {top_k} most relevant chunks that directly answer the query.
    
    USER QUERY: 
    "{user_query}"
    
    CANDIDATE CHUNKS:
    {chunks_text}
    
    Return ONLY the indices of the {top_k} most relevant chunks in order of relevance (best first).
    If no chunks are relevant, return an empty list.
    """
    
    response_schema = {
        "type": "object",
        "properties": {
            "ranked_indices": {
                "type": "array",
                "items": {"type": "integer"},
                "description": f"An ordered list of the top {top_k} chunk indices."
            }
        },
        "required": ["ranked_indices"]
    }
    
    try:
        response = gemini_client.models.generate_content(
            model=settings.GENERATION_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=0.0
            )
        )
        result_json = json.loads(response.text)
        ranked_indices = result_json.get("ranked_indices", [])
        
        valid_indices = [i for i in ranked_indices if 0 <= i < len(candidate_chunks)]
        print(f"--- Gemini Reranker Selected Indices: {valid_indices} ---")
        
        return [candidate_chunks[i] for i in valid_indices[:top_k]]
        
    except Exception as e:
        print(f"Reranking failed (fallback to original order): {e}")
        return candidate_chunks[:top_k]

def production_retrieval_pipeline(user_query: str) -> list[str]:
    """
    The finalized Level 5 Retrieval Pipeline using Gemini as the Reranker.
    """
    print("Stage 1: Gathering 20 broad candidates via Hybrid & Query Intelligence...")
    broad_candidates = advanced_hybrid_search(user_query, top_n=20) 
    
    print("Stage 2: Reranking candidates via Gemini 1.5 Flash...")
    final_best_chunks = gemini_rerank_candidates(user_query, broad_candidates, top_k=3)
    
    return final_best_chunks
    