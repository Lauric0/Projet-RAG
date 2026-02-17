from langchain_community.vectorstores import Chroma
from load_doc_directory import load_documents_from_directory
from check_chunk import split_documents
from langchain_huggingface import HuggingFaceEmbeddings


def create_vector_store(chunks, persist_directory):
    """Create a Chroma vector store from a list of chunk `Document`s."""
    embedding_model = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')

    # Create vector store
    print("Création du vector store...")
    vector_store = Chroma.from_documents(
        documents=chunks,  # list of documents to be embedded and stored
        embedding=embedding_model,  # instance of the embedding model to be used for creating embeddings
        persist_directory=persist_directory,  # directory where the vector store will be persisted on disk
        collection_metadata={"hnsw:space": "cosine"}
    )

    print("---- Finish creating the vector store. ----")
    print(f"Vector store created and stored in :{persist_directory}")

    return vector_store



# Call the function to test create the vector store
# It is only called if this script is run directly, not when imported as a module
if __name__ == '__main__':
    try:
        # Load documents
        print("Loading documents...")
        documents = load_documents_from_directory('data')

        # Split them into chunks
        print("Splitting documents...")
        chunks = split_documents(documents, chunk_size=1000, chunk_overlap=200)
        print(f"Number of chunks: {len(chunks)}")

        # Create the vector store
        vector=create_vector_store(chunks, persist_directory="../db/chroma_db")

    except Exception as e:
        print(f'Execution error:{e}')
