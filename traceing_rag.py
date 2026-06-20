from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()

llm=ChatGroq(model_name="llama-3.3-70B-versatile")

prompt=ChatPromptTemplate.from_template(
    """
Use the following contxt to answer the question.

Context: {context}
Question: {question}

"""
)

#retrieval simulation
def simple_retriever(query):
    docs=[
        "Langsmith is used for tracing llm appications",
        "Langchain is a framework for building llm pipelines",
        "RAG systesm combine retreival and generation"
    ]
    return docs

@traceable(name="retreiver_step")
def retreive(query):
    results=simple_retriever(query)
    return results

query="What is langsmith?"

# response=chain.invoke({
#     "context":"Langsmith helps trace LLM application end to end",
#     "question":"What is langsmith used for?"
# })
# print(response)
retrieved_docs=retreive(query)
print(retrieved_docs)
