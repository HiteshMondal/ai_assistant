from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import pandas as pd
import os

df = pd.read_csv("data.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        doc = Document(
            page_content=row["text"] + "" + row["Review"] + "" + row["Summary"],
            metadata={"source": row["source"], "id": row["id"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(documents)

vector_store = Chroma(
    collection_name="langchain_collection",
    embedding_function=embeddings,
    persist_directory=db_location,
)        

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    vector_store.persist() 

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)