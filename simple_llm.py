from langchain_groq import ChatGroq
from langchain_core.prompts import ChatMessagePromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model_name="llama-3.3-70B-versatile")

prompt=ChatMessagePromptTemplate.from_template(
    """
Use the following contxt to answer the question.

Context: {context}
Question: {question}

"""
)
chain= prompt | llm 

response=chain.invoke({
    "context":"Langsmith helps trace LLM application end to end",
    "question":"What is langsmith used for?"
})
print(response)