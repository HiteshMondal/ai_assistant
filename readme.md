# 🧠 AI Assistant (RAG with Ollama + LangChain + Chroma)

This project is a **retrieval-augmented AI assistant** built with  
- [LangChain](https://www.langchain.com/)  
- [Ollama](https://ollama.ai/) for running local LLMs & embeddings  
- [Chroma](https://www.trychroma.com/) as a vector database  
- Python 🐍  

It lets you **ask questions** and get answers grounded in your own review dataset (`data.csv`).

---

## ⚡ Features
- Retrieval-Augmented Generation (RAG) pipeline
- Embeds your `data.csv` with `OllamaEmbeddings`
- Stores/retrieves vectors in **ChromaDB**
- Local LLM (`tinyllama`) for question answering
- Interactive CLI loop


## 🔧 Setup

Clone & install
```bash
git clone https://github.com/HiteshMondal/ai_assistant.git
cd ai_assistant
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Run once to embed and store documents:
```bash
python vector.py
```
Run the assistant
```bash
python main.py
```