from query import load_retriever, retrieve, build_context, format_sources, dedup_chunks
from model import load_model, generate
import logging
logging.getLogger("transformers").setLevel(logging.ERROR) # to supress warnings

BANNER = """
╔══════════════════════════════════════╗
║               RAGE DB                ║
║        RAG Enabled DataBase          ║
║        exit / quit   — leave         ║
╚══════════════════════════════════════╝
"""

# def parse_input(question: str):
#     if question.startswith(":examples"):
#         return question[9:].strip(), "dataset"
#     else:
#         return question, "paper"

def parse_input(question: str):
    if "examples" in question or "example" in question:
        return question, "dataset"
    else:
        return question, "paper"

def main():
    print(BANNER)
    
    print("Loading retriever...")
    vectorstore, embedder = load_retriever()
    
    print("Loading model...")
    tokenizer, model = load_model()
    
    print("\nReady.\n")
    
    while True:
        try:
            question = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        
        if not question:
            continue
        
        if question.lower() in {"exit", "quit"}:
            print("Exiting.")
            break
        
        question, mode = parse_input(question)
        chunks  = retrieve(vectorstore, question, mode)

        if mode == "dataset":
            chunks  = dedup_chunks(embedder, chunks) # cleaning up duplicates from dataset queries
            print("\nExamples from datasets:\n")
            for i, chunk in enumerate(chunks):
                source = chunk.metadata.get("source", "unknown")
                print(f"[{i+1}] {source}")
                print(chunk.page_content)
                print()
            print("─" * 40 + "\n")
            continue  # skip generate()
        
        context = build_context(chunks)
        answer  = generate(tokenizer, model, question, context)
        sources = format_sources(chunks)

        print(f"\n{answer}\n")
        print(f"Sources:\n{sources}\n")
        print("─" * 40 + "\n")

if __name__ == "__main__":
    main()