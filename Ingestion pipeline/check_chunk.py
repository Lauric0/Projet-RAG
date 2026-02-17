from load_doc_directory import load_documents_from_directory
from langchain_text_splitters import CharacterTextSplitter

#if __name__ == '__main__':
#    try:
#        docs = load_documents_from_directory('data')
#        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#        for i, doc in enumerate(docs[:2]):
#            chunks = splitter.split_text(doc.page_content)
#            print(f"Document {i+1} source={doc.metadata.get('source')} -> {len(chunks)} chunks")
#            print("Preview chunk 1:", chunks[0][:200])
#    except Exception as e:
#        print('ERROR:', e)

def split_documents(documents, chunk_size, chunk_overlap):
    """Split the documents into smaller chunks with overlap to preserve context """

    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(documents)

    if chunks:

        for i, chunk in enumerate(chunks[:5]): # Show the two first splitted documents
            print(f"\n----Chunk {i+1}----:")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Content length: {len(chunk.page_content)} characters") # Show the first 200 characters of the content
            print(f"Content preview: {chunk.page_content}")
            print(f"-"*50)
        
        if len(chunks)>5:
            print(f"\n... and {len(chunks)-5} more chunks.")

    return chunks

# Call the function to test it
if __name__ == '__main__':
    try:
        # Load documentssplit them into chunks
        documents= load_documents_from_directory('data')
        docu =split_documents(documents, chunk_size=1000, chunk_overlap=200)
    except Exception as e:
        print(f'Execution error:{e}')
