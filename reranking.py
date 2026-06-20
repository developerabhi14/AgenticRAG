from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import os
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model="llama-3.3-70B-versatile")
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

PDF_PATH="data/knowledge.pdf"

loader=PyPDFLoader(PDF_PATH)
document=loader.load()

# Text splitting
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks=text_splitter.split_documents(document)
print(f"Created {len(chunks)} chunks")

CHROMA_PATH="./chroma_db"

if not os.path.exists(CHROMA_PATH):
    vectorstore=Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
else:
    vectorstore=Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

retriever=vectorstore.as_retriever(search_kwargs={"k":20})

def retrieve_docs(query: str):
    return retriever.invoke(query)

# reraker
reran_prompt=ChatPromptTemplate.from_template(
    """
    You are a strict relevance evaluator.

    Given a query and a document, 
    assign a relevane score from 0 to 1.

    Return only the score

    query:{query}

    Document: {document}
"""
)

rerank_chain=reran_prompt | llm | StrOutputParser()

def rerank_documents(query, docs):
    scored_docs=[]
    for doc in docs:
        score_text=rerank_chain.invoke({
            "query":query,
            "document": doc.page_content
        })
        try:
            score=float(score_text.strip())
        except:
            score=0.0
        scored_docs.append((doc, score))
    
    scored_docs.sort(
        key= lambda x:x[1],
        reverse=True
    )
    return scored_docs

# answer generation

final_prompt=ChatPromptTemplate.from_template(
    """
    You are a helpful AI Assistant. 
    Answer only from the supplied context.
    If the answer is not present in the context, say "I dont know"

    Context: {context}
    Question: {question}
"""
)
final_chain=final_prompt | llm | StrOutputParser()

def generate_answer(query, top_docs):
    context= "\n\n".join([doc.page_content for doc in top_docs])

    return final_chain.invoke({"context": context, "question":query})

# rag pipeline
def rag_pipeline(query,top_k=10):
    # retriever
    retrieve_document=retrieve_docs(query)
    # reranking
    scored_docs=rerank_documents(query, retrieve_document)

    # topk results
    top_docs=[doc for doc, score in scored_docs[:top_k]]
    # generation
    answer=generate_answer(query, top_docs)

    return answer, scored_docs


query="tell me about key branches of python programming and list me which IDEs can be used for pyton coding"

answer, ranked_doc=rag_pipeline(query)
print(answer)
print(" \n\n")
print(str(ranked_doc[:5]))