from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
llm=ChatGroq(
    model_name="llama-3.3-70B-versatile"
)

# Simple prompt
prompt=ChatPromptTemplate.from_template("""
Answer the following question:

Question: {question} 
""")
chain=prompt | llm

semantic_cache=[]

def store_cache(question, answer):
    question_embedding=embeddings.embed_query(question)
    semantic_cache.append(
        {
            "question":question,
            "embedding":question_embedding,
            "answer": answer
        }
    )

def search_cache(question, threshold=0.85):
    if not semantic_cache:
        return None
    
    query_embedding=embeddings.embed_query(question)

    for item in semantic_cache:
        score=cosine_similarity(
            [query_embedding],
            [item['embedding']]
        )[0][0]

        if score>=threshold:
            print("Semantic cache hit")
            return item['answer']
    return None

def semantic_rag(question):
    cached_answer=search_cache(question)
    if cached_answer:
        return cached_answer
    
    print("Running LLM Pipeline")

    response=chain.invoke({
        "question":question
    })
    answer=response.content

    store_cache(
        question, answer
    )
    return answer


question="What is LangChain?"
answer=semantic_rag(question)

print(answer)

print("**************\n\n")

question="Explain Langchain to me"
answer=semantic_rag(question)
print(answer)
