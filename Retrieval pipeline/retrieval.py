from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from transformers import pipeline




embedding_model = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')

db=Chroma(
    persist_directory="../db/chroma_db",
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
    )

# Create a retriever from the vector store with a specified number of nearest neighbors to return
# It's the 5 first chuncks that are most similar to the query that will be returned as relevant context for answering the question

retriever = db.as_retriever(search_kwargs={"k": 5}) 

# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 3,
#         "score_threshold": 0.3  # Return chunks with a similarity score above 0.3
#         }
#     )

query = "Who is facebook founder?"

relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")

# Display the results

print("--- Relevant Context ---")

for i, doc in enumerate(relevant_docs,1):
    print(f"Document {i}:\n{doc.page_content}\n")


# Combine the query and the relevant document contents

mixed_content = f"""Based on the following context answer the following question: {query}

Document 1: 
{chr(10).join([f"-- {doc.page_content}" for doc in relevant_docs])}

Please provide a concise and accurate answer to the question using only the information from the provided documents. If the answer cannot be found in the documents, please state that explicitly.
"""

def extract_answer_from_docs(query, docs):
    import re
    combined = "\n".join([d.page_content for d in docs])

    # 1) Try to find explicit 'Founders' or 'Founder' lines
    m = re.search(r'(?mi)founders?[:\n]\s*(.+)', combined)
    if m:
        # take first matching block (may contain multiple names separated by commas or newlines)
        block = m.group(1).strip()
        # split on comma or newline
        parts = re.split(r'[,\n]+', block)
        names = [p.strip() for p in parts if p.strip()]
        if names:
            return ", ".join(names)

    # 2) Look for 'co-founder' occurrences and extract nearby capitalized names
    for match in re.finditer(r'(?i)(co-?founder|cofounder|founder)[^\.\n]*', combined):
        snippet = match.group(0)
        names = re.findall(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', snippet)
        if names:
            return ", ".join(names)

    # 3) Search sentences mentioning 'founder' and extract capitalized name sequences
    sentences = re.split(r'(?<=[\.!?])\s+', combined)
    for s in sentences:
        if re.search(r'(?i)founder', s):
            names = re.findall(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', s)
            if names:
                return ", ".join(names)

    # 4) Fallback: try to find a 'Founders' header with a list below it
    m2 = re.search(r'(?mi)Founders\s*(?:[:\n])+([\s\S]{1,200})', combined)
    if m2:
        lines = m2.group(1).strip().splitlines()
        names = [ln.strip() for ln in lines if ln.strip() and len(ln.split())<=4]
        if names:
            return ", ".join(names)

    return "Answer not found in the provided documents."


# Use local extraction instead of calling an external inference endpoint
print("--- Local QA Answer (transformers pipeline) ---")

# Load a local extractive QA model (will download if not present)
qa = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

best = {"score": 0.0, "answer": "Answer not found in the provided documents."}
for i, doc in enumerate(relevant_docs, 1):
    try:
        res = qa(question=query, context=doc.page_content)
        score = float(res.get("score", 0.0))
        if score > best["score"]:
            best = {"score": score, "answer": res.get("answer", ""), "doc_index": i}
    except Exception:
        continue

print("Answer:", best["answer"]) 
print(f"(source document: {best.get('doc_index', 'N/A')}, score={best['score']:.3f})")