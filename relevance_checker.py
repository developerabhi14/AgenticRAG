from typing import TypedDict, List
from langgraph.graph import START, END

from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model="llama-3.3-70b-versatile")


# Documents
raw_docs = [
    Document(page_content="""
    In production AI systems, retrieval quality is often degraded due to noisy embeddings,
    outdated documents, and poor chunking strategies. Many systems fail when documents
    contain overlapping information across multiple domains like finance and healthcare.
    """),

    Document(page_content="""
    Query rewriting improves retrieval performance by reformulating ambiguous user queries
    into semantically richer versions. This is especially useful in multi-hop reasoning tasks
    where a single query is insufficient.
    """),

    Document(page_content="""
    LangGraph enables cyclical AI workflows where agents can loop between reasoning steps,
    such as retrieval, evaluation, and reflection. This allows systems to correct mistakes
    instead of producing a single static output.
    """),

    Document(page_content="""
    A common failure in RAG systems is retrieval hallucination, where irrelevant chunks
    are still passed into the LLM due to lack of relevance grading.
    """),

    Document(page_content="""
    Reflection-based AI systems evaluate their own outputs using a critic model or
    self-evaluation prompt, improving response quality through iterative refinement.
    """),

    Document(page_content="""
    In enterprise AI, multi-step reasoning pipelines are preferred over single-shot
    retrieval systems because they allow better control, debugging, and observability.
    """)
]

splitter=RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

docs=splitter.split_documents(raw_docs)

embedding=HuggingFaceBgeEmbeddings(model_name="all-MiniLM-L6-V2")

vectorstore=Chroma.from_documents(
    docs,
    embedding=embedding,
    persist_directory="./myvectorstore"
)

retriever=vectorstore.as_retriever(search_kwargs={"k":3})

# Agent State
class AgentState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[Document]
    generation: str
    relevance: str
    retry_count: int

# Query rewriter agent
def rewrite_query(state: AgentState):
    prompt=ChatPromptTemplate.from_template("""
                                            You are a query optimization agent. 

                                            Rewrite the user quetion to improve retrieval from a knowledge base.

                                            make it more specific and semnatically rich

                                            Question: {question}
                                            """)
    
    chain= prompt | llm

    rewritten=chain.invoke({
        "question":state['question']
    }).content
    print("\n****************")
    print("Rewritten Query:",rewritten)
    return {'rewritten_question': rewritten}

# Retrieval Agent

def retrieve(state: AgentState):
    query=state['rewritten_question']

    docs=retriever.invoke(query)

    print("\n ***************")
    print("Retrieved docs:", docs)
    return {"documents":docs}


# Relevance Grader
def grade_documents(state: AgentState):
    question=state['question']
    docs=state['documents']
    context= "\n\n".join([d.page_content for d in docs])
    prompt=ChatPromptTemplate.from_template(
        """
        You are a strict relevance evaluator.

        Determine of the retrieved context is sufficient to answer the question.

        Question:{question}

        Context: {context}

        Respond ony with: relavant or not relevant
        """
    )
    chain=prompt | llm

    result=chain.invoke({
        'question':question,
        "context": context
    }).content

    print("\n **************")
    print("Relevace result:", result)
    return {'relevance': result}

# Answer generation
def generate(state: AgentState):
    context="\n\n".join([d.page_content for d in state['documents']])

    prompt=ChatPromptTemplate.from_template(
        """
    You are an expert AI system designer.
    Answer the question using only the context below

    Context:{context}

    Question: {question}
    """
    )
    chain=prompt | llm
    answer=chain.invoke({
        "context":context,
        "question": state['question']
    }).content
    return {'generation': answer}

# Decision Logic

def decide(state: AgentState):
    if state['relevance']=="relevant":
        return "generate"
    
    if state['retry_count']>=2:
        return "generate"
    
    return "rewrite"


# Retry Tracker
def retry_tracker(state: AgentState):
    return {"retry_count":state['retry_count']+1}

# Agentic RAG Workflow
graph=StateGraph(AgentState)