from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path
from sentence_transformers import util
import torch


CHROMA_DIR = Path("../db/chroma")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2" # same as in the ingest

SYSTEM_PROMPT = """Answer the question using only the provided context. 
Be precise and technical. 
If the context does not contain enough information, say so."""


def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name = EMBED_MODEL,
        model_kwargs = {"device": "cuda"},
        encode_kwargs = {"normalize_embeddings": True},
    )
    vectorstore = Chroma(
        persist_directory = str(CHROMA_DIR),
        embedding_function = embeddings,
    )
    return vectorstore, embeddings


def retrieve(vectorstore, question: str, mode: str = "both"):
    if mode == "dataset":
        return vectorstore.similarity_search(
            question, k = 10,
            filter={"type": "dataset"}
        )
    else:
        return vectorstore.similarity_search(
            question, k = 3,
            filter={"type": "paper"}
        )

def dedup_chunks(embedder, chunks: list, threshold: float = 0.95):
    # To prevent duplicates in the response
    if not chunks:
        return chunks
    
    texts = [c.page_content for c in chunks]
    embeddings = embedder._client.encode(texts, convert_to_tensor=True)
    
    keep = []
    for i, chunk in enumerate(chunks):
        too_similar = False
        for j in keep:
            score = util.cos_sim(embeddings[i], embeddings[j])
            if score > threshold:
                too_similar = True
                break
        if not too_similar:
            keep.append(i)
    
    return [chunks[i] for i in keep]

def build_context(chunks: list):
    return "\n\n".join(
        f"[{c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for c in chunks
    )


def format_sources(chunks: list):
    seen = set()
    sources = []
    for c in chunks:
        source  = c.metadata.get("source", "unknown")
        section = c.metadata.get("section", "")
        key     = f"{source}/{section}"
        if key not in seen:
            seen.add(key)
            sources.append(f"  - {source}" + (f" — {section}" if section else ""))
    return "\n".join(sources)