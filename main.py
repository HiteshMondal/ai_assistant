# main.py
from langchain_ollama.llms import OllamaLLM # type: ignore
from langchain_core.prompts import ChatPromptTemplate # type: ignore
from vector import retriever

# Load model
model = OllamaLLM(model="tinyllama", temperature=0.1)

# Prompt template
template = """
You are a helpful assistant. Answer the following question: {question}
Here is some review data: {reviews}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    question = input("Enter your question (or 'exit' to quit): ")
    if question.lower() == 'exit':
        break

    # Fetch review data from retriever
    docs = retriever.invoke(question)
    reviews_text = "\n".join([d.page_content for d in docs]) if docs else "No relevant reviews found."

    # Pass user’s actual question and retrieved reviews
    result = chain.invoke({"reviews": reviews_text, "question": question})

    print("\nAnswer:", result, "\n")
