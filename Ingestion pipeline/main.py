from load_doc_directory import load_documents_from_directory
from check_chunk import split_documents
from vector_store import create_vector_store


def main():
    print("Bienvenue dans le pipeline d'ingestion de documents.")
    # 1. check the folder and load documents
    documents= load_documents_from_directory(documents_path="../data")
    # 2. split documents into chunks
    chunks = split_documents(documents)
    # 3. create vector store
    vector_store = create_vector_store(chunks, persist_directory="db/chroma_db")
    # 4. save vector store to disk

if __name__ == "__main__":
    main()