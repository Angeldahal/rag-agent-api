import os
from typing import Dict, Any, List, Tuple

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnableMap, RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

from .config import settings


RAG_PROMPT = ChatPromptTemplate.from_template(
    "Answer the user question using the provided context. \n"
    "If the answer is not in the context, say you don't know. \n\n"
    "Context: \n{context}\n\nQuestion: {question}\n"
    "Return a concise answer and cite snippets when possible."
)

def _retriever():
    """
    Retrieves k(4) documents with the highest similarity score from the vector database.
    """
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    db = Chroma(persist_directory=settings.persist_dir, embedding_function=embeddings)
    return db.as_retriever(search_kwargs={"k": 4})


def _llm():
    """
    Loads Gemini model if api key is available.
    """
    os.environ["GOOGLE_API_KEY"] = settings.google_api_key or os.getenv("GOOGLE_API_KEY", "")
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

def _format_docs(docs) -> Tuple[str, List[Dict[str, Any]]]:
    context = []
    cites = []
    for i, d in enumerate(docs):
        meta = d.metadata or {}
        src = meta.get("source") or meta.get("file_path") or meta.get("path") or "unknown"
        page = meta.get("page", meta.get("page_number", ""))
        context.append(f"[{i}] {d.page_content[:1200]}")
        cites.append({"source": src, "page": page})
    return "\n\n".join(context), cites





def answer(question: str) -> Dict[str, Any]:
    """
    This creates a parallel mapping step. It formats the user inputs by invoking _format_docs internal function and passes it through the series of steps which includes adding RAG prompt, passing through llm and finally parsing the output. And invoke the chain
    """

    retriever = _retriever()
    llm = _llm()

    docs = retriever.get_relevant_documents(question)
    ctx, cites = _format_docs(docs)
    
    chain = RunnableMap({
        "context": lambda _: ctx,
        "question": RunnablePassthrough()
    }) | RAG_PROMPT | llm | StrOutputParser()

    return {"answer": chain.invoke(question), "citations": cites}
