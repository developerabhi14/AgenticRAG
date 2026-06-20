from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(
    model_name="llama-3.3-70B-versatile"
)

documents=[
     Document(
        page_content="""
        LangSmith is a platform created for debugging,
        monitoring, and evaluating LLM applications.

        It provides tracing capabilities for LangChain
        applications and helps developers understand
        how their AI systems behave in production.
        """,
        metadata={"source": "langsmith.txt"}
    ),
    Document(
        page_content="""
        LangChain is a framework for building applications
        powered by large language models.

        It provides tools for prompts, chains, agents,
        retrieval augmented generation, and integrations.
        """,
        metadata={"source": "langchain.txt"}
    ),
    Document(
        page_content="""
        Vector databases store embeddings and allow
        similarity search.

        They are commonly used in RAG systems to find
        relevant context for user queries.
        """,
        metadata={"source": "vector_db.txt"}
    ),
     Document(
        page_content="""
        Python is a programming language used for AI,
        machine learning, automation, and web development.

        Many AI frameworks are implemented using Python.
        """,
        metadata={"source": "python.txt"}
    )
]

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore=Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="compression_demo"
)

retriever=vectorstore.as_retriever(search_kwargs= {"k":4})

extraction_prompt=ChatPromptTemplate.from_template(
     """Given the target user query and a document context block, extract only the verbatim facts 
that directly correlate to answering the query. If the document block does not contain 
any information relative to the user query, reply explicitly with "NO_RELEVANT_CONTEXT".

Document:
{page_content}

User Query: {query}

Extracted Context Block:"""
)

extraction_chain=extraction_prompt | llm

def contextual_compressor_piepline(inputs: dict) -> list[Document]:
    """
    Evaluate retrieved chunk, dynamically filter blocs using an LLM
    """
    query=inputs['query']
    retrieved_docs=inputs['documents']
    compresed_docs=[]

    for doc in retrieved_docs:
        response=extraction_chain.invoke({
            "page_content":doc.page_content,
            "query":query
        })
        extracted_text=response.content.strip()

        if extracted_text and "NO_RELEVANT_CONTEXT" not in extracted_text:
            compresed_docs.append(Document(page_content=extracted_text, metadata=doc.metadata))
    
    return compresed_docs

compression_layer=RunnableLambda(contextual_compressor_piepline)

rag_prompt=ChatPromptTemplate.from_template(
"""Answer the question using only the provided context.

Context:
{context}

Question:
{question}
"""
)

def ask_rag(question:str):
    raw_docs=retriever.invoke(question)
    compressed_docs=compression_layer.invoke(
        {
            "query":question,
            "documents":raw_docs
        }
    )
    context_str="\n\n".join([doc.page_content for doc in compressed_docs])

    response=(rag_prompt | llm).invoke({
        "context":context_str,
        "question":question
    })

    return {
        "answer": response.content,
        "documents_used":len(compressed_docs),
        "context":context_str
    }

result=ask_rag("What is langsmith used for?")
print(result['answer'])
print("No of relevat documents:",result['documents_used'])



