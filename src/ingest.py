#Libraries
import os
import pandas as pd
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


RAW_DATA_DIR = Path("data/raw")
CHROMA_DIR   = Path("db")
EMBED_MODEL  = "sentence-transformers/all-mpnet-base-v2"

CHUNK_SIZE    = 512
CHUNK_OVERLAP = 64

# def load_pdf(path: Path):
#     loader = PyPDFLoader(str(path))
#     docs = loader.load()
#     # tag chunks with its source
#     for doc in docs:
#         doc.metadata["source_type"] = "paper"
#         doc.metadata["filename"] = path.name
#     return docs


def load_csv(path: Path):
    df = pd.read_csv(path)
    docs = []

    for _, row in df.iterrows():
        # join all fields into one string so context is preserved
        content = " | ".join(f"{col}: {val}" for col, val in row.items()
                             if pd.notna(val))
        from langchain.schema import Document
        docs.append(Document(
            page_content=content,
            metadata={
                "source_type": "dataset",
                "filename": path.name
            }
        ))
    return docs


def load_markdown(path: Path):
    loader = TextLoader(str(path), encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.metadata["source_type"] = "reference"
        doc.metadata["filename"]    = path.name
    return docs


def load_all_docs(data_dir: Path):
    all_docs = []
    loaders = {#".pdf" : load_pdf, 
        ".csv": load_csv, ".txt" : load_markdown}

    for file in data_dir.rglob("*"):
        suffix = file.suffix.lower()
        if suffix in loaders:
            print(f"Loading {file}")
            try:
                docs = loaders[suffix](file)
                all_docs.extend(loaders[suffix](file))
                print(f"  → {len(docs)} document(s)")
            except Exception as e:
                print(f"Error loading {file}: {e}")

    return all_docs


def chunk_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators = ["\n\n", "\n", ". ", " ", ""]
    )

    to_chunk = [d for d in docs if d.metadata.get("source_type") != "dataset"]
    pre_chunked = [d for d in docs if d.metadata.get("source_type") == "dataset"]

    chunked = splitter.split_documents(to_chunk)
    print(f"Chunked {len(to_chunk)} docs : {len(chunked)} chunks")

    return chunked + pre_chunked


def build_vectorstore(chunks: list) -> Chroma:
    print(f"\nLoading embedding model: {EMBED_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name = EMBED_MODEL,
        model_kwargs = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )

    print(f"Embedding {len(chunks)} chunks into ChromaDB")
    CHROMA_DIR.mkdir(parents = True, exist_ok = True)

    vectorstore = Chroma.from_documents(
        documents = chunks,
        embedding = embeddings,
        persist_directory = str(CHROMA_DIR),
    )

    print(f"Done. Vectorstore saved to {CHROMA_DIR}")
    return vectorstore


def main():
    docs   = load_all_docs(RAW_DATA_DIR)
    print(f"\nTotal documents loaded: {len(docs)}")

    chunks = chunk_documents(docs)
    print(f"Total chunks to embed: {len(chunks)}")

    vectorstore = build_vectorstore(chunks)

    # Check
    print("\nSanity check")
    results = vectorstore.similarity_search("prompt injection attack", k = 3)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] {r.metadata.get('filename', 'unknown')}")
        print(r.page_content[:200], "...")


if __name__ == "__main__":
    main()