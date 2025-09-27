import os, glob
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from .config import settings

def _load_paths(data_dir: str) -> List[str]:
    """
    Load paths for the files in the data directory.
    """
    exts = ("*.pdf", "*.txt", "*.md", "*.markdown")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(data_dir, e))
    return files


def load_documents(data_dir: str = "data"):
    """
    Load the actual contents of the files in the data directory.
    """
    docs = []
    for p in _load_paths(data_dir):
        p_lower = p.lower()
        if p_lower.endswith(".pdf"):
            docs += PyPDFLoader(p).load()
        elif p_lower.endswith(".txt"):
            docs += TextLoader(p, encoding="utf-8").load()
        else:
            docs += UnstructuredMarkdownLoader(p).load()
    return docs


def build_vectorstore(data_dir: str = "data"):
    """
    Load the documents into a vector database (Chroma) with the chunk size from config file and overlapping strategy. 
    Flow:
    Load docs -> Split -> Embedding -> Store in DB.
    """
    docs = load_documents(data_dir)
    
    for d in docs:
        meta = d.metadata or {}

        if "source" not in meta:
            p = meta.get("file_path") or meta.get("path")
            if p:
                meta["source"] = os.path.basename(p)
            else:
                meta["source"] = "unknown"
        d.metadata = meta

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=settings.persist_dir
    )
    vs.persist()
    return vs
