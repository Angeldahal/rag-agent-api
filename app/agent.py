import os
from typing import Optional, Dict, Any

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.tools import Tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentType, initialize_agent

from .config import settings


def _retrieval_tool():
    """
    Similar to the retriever function in rag but built for an agent.
    """
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    db = Chroma(persist_directory=settings.persist_dir, embedding_function=embeddings)
    retr = db.as_retriever(search_kwargs={"k": 4})

    def _search(q: str) -> str:
        docs = retr.get_relevant_documents(q)
        return "\n\n".join([d.page_content[:1000] for d in docs])
    
    return Tool(
        name="vector_retrieval",
        description="useful for looking up facts from the knowledge base",
        func=_search
    )


def _calculator_tool():
    """
    Calculator Agent.
    """
    def _calc(expr: str) -> str:
        try:
            print("Calculating...")
            return str(eval(expr, {"__builtins__": {}}))
        except Exception as e:
            return f"calc error: {e}"
    return Tool(
        name="Calculator",
        description="evaluate simple math expressions",
        func=_calc
    )


def run_agent(query: str) -> Dict[str, Any]:
    """
    Running the two agents mentioned above.
    """
    os.environ["GOOGLE_API_KEY"] = settings.google_api_key or os.getenv("GOOGLE_API_KEY", "")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    tools = [_retrieval_tool(), _calculator_tool()]
    agent = initialize_agent(
        tools=tools, llm=llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=False
    )
    result = agent.invoke({"input": query})
    return {"output": result["output"]}
