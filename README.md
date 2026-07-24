# Athena RAG Agent

Athena is a Retrieval-Augmented Generation (RAG) assistant built with FastAPI, ChromaDB, Google Gemini, and LangChain components. It is designed to ingest PDF documents, store them in a private vector knowledge base, and answer user queries by combining retrieval and generation in a controlled agent workflow.

## Key Features

- PDF ingestion and chunking
- Incremental embedding storage in ChromaDB
- Hybrid retrieval with dense and sparse search
- Gemini-powered query intelligence and reranking
- Tool-enabled agent workflow with retrieval routing
- Simple API endpoints for upload and query

## Project Structure

- `backend/main.py`
  - FastAPI application exposing upload and query endpoints
  - Connects ingestion, retrieval, and the research agent

- `backend/core/config.py`
  - Centralized settings management using `pydantic-settings`
  - Configuration for Gemini API keys, Chroma persistence path, model names, and LangChain tracing

- `backend/services/ingestion.py`
  - Extracts text from uploaded PDFs
  - Splits text into overlapping chunks using `RecursiveCharacterTextSplitter`
  - Generates deterministic chunk IDs to avoid duplicates
  - Embeds new chunks with Gemini embeddings and stores them in ChromaDB

- `backend/services/retrieval.py`
  - Implements the retrieval pipeline used by the assistant
  - Performs hybrid search combining vector retrieval and BM25 sparse search
  - Applies reciprocal rank fusion (RRF) to merge candidate lists
  - Uses Gemini reranking to select the best context chunks

- `backend/services/query_intelligence.py`
  - Uses Gemini to generate query expansions and HyDE hypothetical documents
  - Improves retrieval quality by broadening search vectors and candidate coverage

- `backend/services/gemini.py`
  - Creates the shared Gemini client instance used across services

- `backend/agents/research_agent.py`
  - Builds the actual agent workflow
  - Decides whether a query should search the private knowledge base
  - Executes database retrieval with a tool when needed
  - Synthesizes the final answer using Gemini

## Architecture Overview

Athena is designed as a layered RAG system:

1. **Ingestion**
   - PDF files are uploaded through the API
   - Each PDF page is split into text chunks and embedded
   - Chunks are stored in ChromaDB with metadata

2. **Query Intelligence**
   - The user query is expanded using Gemini
   - A hypothetical answer document is generated (HyDE)
   - This helps the vector search understand the intent better

3. **Retrieval Pipeline**
   - Dense search over embeddings for the original query, expanded queries, and HyDE document
   - Sparse BM25 search over stored documents
   - Results are fused using Reciprocal Rank Fusion
   - Gemini reranks the top candidates for best relevance

4. **Agent Orchestration**
   - `research_agent.py` routes the request through a reasoning node
   - If it determines that retrieval is needed, it calls the database search tool
   - Final answer generation uses the retrieved context or falls back to direct response

## Installation

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

## Configuration

Create a `.env` file at the project root with the following values:

```env
GEMINI_API_KEY=your_gemini_api_key
CHROMA_PERSIST_DIR=./backend/chroma_db
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=Athena_Local
```

If you want to override the embedding or generation models, edit `backend/core/config.py` or set additional environment variables.

## Running Athena

Start the API server from the project root:

```bash
cd backend
uvicorn main:app --reload
```

The app will be available at `http://localhost:8000`.

## API Endpoints

- `POST /api/upload`
  - Upload a PDF file
  - The PDF is extracted, chunked, embedded, and added to ChromaDB

- `POST /api/agent_query`
  - Send a JSON payload with a `query` field
  - The assistant decides whether to search the uploaded knowledge base
  - Returns a generated answer

Example request:

```bash
curl -X POST "http://localhost:8000/api/agent_query" \
  -H "Content-Type: application/json" \
  -d '{"query":"What is in the uploaded document?"}'
```

## Notes

- The agent uses a small search limit to avoid repeated retrieval calls and preserve efficiency.
- ChromaDB persistence is enabled by default through `settings.CHROMA_PERSIST_DIR`.
- `generation.py` also contains a RAG query helper that can be reused for direct retrieval-based generation.

## Improvements and Extensions

This RAG agent is ready to extend with:

- chat history management for multi-turn conversations
- support for multiple document types
- enhanced tool routing and additional tools
- user authentication and access control
- more sophisticated retrieval ranking and chunk filtering

## License

This project is provided as-is for research and prototyping.
