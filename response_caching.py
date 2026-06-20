from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

llm=ChatGroq(
    model_name="llama-3.3-70B-versatile"
)

# Simple prompt
prompt=ChatPromptTemplate.from_template("""
Answer the following question:

Question: {question} 
""")
chain=prompt | llm

response_cache={}

def get_answer(question:str):
    if question in response_cache:
        print("Cache hit")
        return response_cache[question]
    print("LLM Call")
    response=chain.invoke({"question":question})
    answer=response.content
    response_cache[question]=answer
    return answer

question="What is LangChain?"

answer=get_answer(question)

print(answer)

print("************************************")
answer1=get_answer(question)

print(answer1)
