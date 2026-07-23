from rank_bm25 import BM25Okapi
from core.config import settings
from services.ingestion import collection
from services.gemini import gemini_client


def get_all_documents():
    """Fetch all documents from chroma to build the BM25 index."""
    all_data = collection.get()
    return all_data['ids'],all_data['documents']

def reciprocal_rank_fusion(dense_results:list,sparse_results:list,k:int=60)->list:
    """
    Combines dense and sparse ranked lists using RRF.
    Expects lists of dictionaries: [{"id": "...", "text": "..."}, ...]
    """
    rrf_scores ={}
    chunk_map ={}
    
    for rank,doc in enumerate(dense_results):
        doc_id = doc['id']
        chunk_map[doc_id] = doc['text']
        rrf_scores[doc_id] = rrf_scores.get(doc_id,0.0)+(1.0/(k+rank+1))
        
    for rank,doc in enumerate(sparse_results):
        doc_id = doc['id']
        chunk_map[doc_id] = doc['text']
        rrf_scores[doc_id] = rrf_scores.get(doc_id,0.0)+(1.0/(k+rank+1))
    
    sorted_ids = sorted(rrf_scores.keys(),key=lambda x: rrf_scores[x],reverse=True)
    
    return [chunk_map[doc_id] for doc_id in sorted_ids]

def hybrid_search(user_query:str,top_n:int=3)->list:
    """Executes both vector and keywword search, then fuses them"""
    
    query_vector = gemini_client.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=user_query
    ).embeddings[0].values
    
    dense_response = collection.query(
        query_embeddings=[query_vector],
        n_results=10
    )
    
    dense_results = [
        {"id":dense_response['ids'][0][i],"text":dense_response['documents'][0][i]}
        for i in range(len(dense_response['ids'][0]))
    ]
    #sparse search
    
    doc_ids,doc_texts = get_all_documents()
    
    if not doc_texts:
        return []
    
    tokenized_corpus = [doc.lower().split(" ") for doc in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    
    tokenized_query = user_query.lower().split(" ")
    
    doc_scores = bm25.get_scores(tokenized_query)
    
    sparse_scored_docs = list(zip(doc_ids,doc_texts,doc_scores))
    sparse_scored_docs.sort(key=lambda x: x[2],reverse=True)
    
    sparse_results = [
        {"id":doc[0],"text":doc[1]}
        for doc in sparse_scored_docs[:10]
    ]
    
    final_ranked_chunks = reciprocal_rank_fusion(dense_results,sparse_results)
    
    return final_ranked_chunks[:top_n]



    