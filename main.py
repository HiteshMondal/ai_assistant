from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="tinyllama", temperature=0.1)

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

    reviews = retriever.invoke({"query": question})

    result = chain.invoke({"reviews": "The product is great! I love it. The service was excellent.", "question": "What do people think about the product?"})
    print(result)