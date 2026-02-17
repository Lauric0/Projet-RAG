import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from dotenv import load_dotenv

load_dotenv()

def load_documents_from_directory(documents_path):
    """Load all text files in this directory """

    # Trouver le chemin du dossier où se situe les documents à charger
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Remonter d'une niveau pour accéder au dossier data
    documment_src = os.path.join(current_dir,"..", documents_path) 

    # Check if directory exists and is not empty
    if not os.path.exists(documment_src):
        raise FileNotFoundError(f"The folder '{documment_src}' does not exist.Please create it and add your files.")
    
    # Load all the text files in the directory
    loader = DirectoryLoader(
        documment_src,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if len(documents)==0:
        raise FileNotFoundError(f'No .txt files found in {documents_path}.Please add your documents.')
    
    for i, doc in enumerate(documents[:2]): # Show the two first documents
        print(f"\nDocuments {i+1}:")
        print(f"Source: {doc.metadata['source']}")
        print(f"Content length: {len(doc.page_content)} characters") # Show the first 200 characters of the content
        print(f"Content preview: {doc.page_content[:200]}...")
        print(f"Metadata: {doc.metadata}")
    
    return documents



if __name__ == "__main__":
    try:
        # Load documentssplit them into chunks
        docu =load_documents_from_directory('data')
    except Exception as e:
        print(f'Execution error:{e}')