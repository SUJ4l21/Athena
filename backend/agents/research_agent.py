from typing import Annotated,Sequence,TypedDict
from langchain_core.messages import BaseMessage,HumanMessage,SystemMessage,AIMessage,ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph,END
from langgraph.graph.message import add_messages
from core.config import settings
from services.retrieval import production_retrieval_pipeline
from langchain_core.tools import tool
import json
from google.genai import types
from services.gemini import gemini_client

MAX_SEARCH_LIMIT = 1

class AgentState(TypedDict):
    messages :Annotated[Sequence[BaseMessage],add_messages]
    retrieved_context :str
    final_response :str
    requires_tool: bool
    current_query: str
    search_count: int
    
@tool
def search_database_tool(query:str)->str:
    """
    Search the user's private knowledge base.

    Use this tool whenever the question is about:
    - the user or their background
    - their projects, resume, notes, or uploaded documents
    - any proper noun, person, project, or organization that may belong to the user's private knowledge base
    - information that cannot be confidently answered from general knowledge

    Do NOT use this tool for common factual or educational questions.
    """
    
    print(f"\n[ToolExecution] Agent decided to search for :{query}")
    chunks = production_retrieval_pipeline(query)
    return "\n\n".join(chunks)

llm = ChatGoogleGenerativeAI(
    model=settings.GENERATION_MODEL,
    google_api_key=settings.GEMINI_API_KEY,
    temperature=0.2
)

llm_with_tools = llm.bind_tools([search_database_tool])


#Nodes

def reasoning_agent(state: AgentState):
    """
    The Fast Router: Evaluates if the query requires database search.
    Outputs ONLY a boolean decision.
    """
    print("--- NODE: Reasoning Agent (Fast Router) ---")
    
    search_count = state.get("search_count", 0)
    existing_context = state.get("retrieved_context", "")
    active_query = state["current_query"]
    
    if search_count >= MAX_SEARCH_LIMIT:
        print(f"[Circuit Breaker] Search count reached limit ({search_count}/{MAX_SEARCH_LIMIT}). Forcing generation.")
        return {"requires_tool": False}
    
    if existing_context and existing_context.strip():
        print("[Router] Context already present. No further tool calls needed.")
        return {"requires_tool": False}
    
    
    prompt = f"""
    You are a routing classifier for an AI assistant.

Your task is to determine whether the user's query REQUIRES retrieving information from a knowledge base or vector database.

You are a retrieval router.

Return ONLY:

True
False

Return True if answering the query would benefit from searching the user's private knowledge base.

This includes:
- questions about the user
- their projects
- their documents
- uploaded files
- company-specific information
- internal documentation
- unknown people or project names
- proper nouns that are likely private entities

Return False if the query is general knowledge that can be answered confidently without retrieval.

When uncertain, ask:

"Could this information reasonably exist only in the user's private database?"

If yes, return True.

User Query:
"{active_query}"
    """
    
    response_schema = {
        "type": "object",
        "properties": {
            "requires_tool": {"type": "boolean"}
        },
        "required": ["requires_tool"]
    }
    
    
    response = gemini_client.models.generate_content(
        model=settings.GENERATION_MODEL, 
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.0 
        )
    )
    
    decision_json = json.loads(response.text)
    requires_tool = decision_json.get("requires_tool", True)
    
    print(f"[Router Decision] Requires Tool: {requires_tool}")
    
    return {"requires_tool": requires_tool}

def execute_tools(state:AgentState):
    """The hands: Actually runs the retrieval piipeline if the agent callss the tools"""
    
    query_to_search = state["current_query"]
    current_count = state.get("search_count", 0)
    
    print(f"[Tool Execution #{current_count + 1}] Searching DB for: '{query_to_search}'")
    result = search_database_tool.invoke({"query": query_to_search})
    
    return {
        "retrieved_context": result,
        "search_count": current_count + 1  
    }
    
     

def generate_final_answer(state: AgentState):
    """Synthesizes the final answer."""
    print("--- NODE: Generating Final Answer ---")
    
    context = state.get("retrieved_context", "")
    active_query = state["current_query"]
    
    if context:
        prompt = f"""
        You are an expert AI assistant. Answer the user's question using the provided context.
        You may also refer to previous conversational context if necessary.
        
        CONTEXT:
        {context}
        
        USER QUESTION:
        {active_query}
        """
    else:
        prompt = active_query 
        
    messages_to_send = state["messages"] + [HumanMessage(content=prompt)]
    
    response = llm.invoke(messages_to_send)
    
    return {
        "messages": [AIMessage(content=response.content)],
        "final_response": response.content[0]['text']
    }


def should_continue(state: AgentState):
    """Determines where to go after the Reasoning Agent thinks."""
    
    requires_tool = state['requires_tool']
    search_count = state.get("search_count", 0)
    
    if requires_tool and search_count< MAX_SEARCH_LIMIT:
        return 'execute_tools'
    else:
        return 'generate_final_answer'



workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", reasoning_agent)
workflow.add_node("execute_tools", execute_tools)
workflow.add_node("generate_final_answer", generate_final_answer)

# Add edges
set =0
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "execute_tools": "execute_tools",
        "generate_final_answer": "generate_final_answer"
    }
)
workflow.add_edge("execute_tools", "agent")
workflow.add_edge("generate_final_answer", END)

app = workflow.compile()