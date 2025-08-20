from langchain_ollama import OllamaEmbeddings # type: ignore
from langchain_chroma import Chroma # type: ignore
from langchain_core.documents import Document # type: ignore
import pandas as pd # type: ignore
import os

# Load dataset
df = pd.read_csv("data.csv")

# Initialize embeddings
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# ChromaDB location
db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        # Safely get columns (default to empty string if missing)
        text = str(row.get("text", ""))
        review = str(row.get("Review", ""))
        summary = str(row.get("Summary", ""))

        doc = Document(
            page_content=f"{text}\n{review}\n{summary}",
            metadata={
                "source": row.get("source", "unknown"),
                "id": str(row.get("id", i))
            }
        )
        ids.append(str(i))
        documents.append(doc)

# Create / load vector store
vector_store = Chroma(
    collection_name="langchain_collection",
    embedding_function=embeddings,
    persist_directory=db_location,
)

# If first run, add and persist documents
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    vector_store.persist()

# Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)
