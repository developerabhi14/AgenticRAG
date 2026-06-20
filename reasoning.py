from typing import TypedDict, List
from langgraph.graph import StateGraph, END

from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()
# LLM

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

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

# Chunking + Embedding + VectorStore

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

docs = splitter.split_documents(raw_docs)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(
    docs,
    embedding=embedding,
    persist_directory="./agentic_rag_llama_db"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Agent State

class AgentState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[Document]
    generation: str
    relevance: str
    retry_count: int

# Qeury Rewriter

def rewrite_query(state: AgentState):

    prompt = ChatPromptTemplate.from_template("""
    You are a query optimization engine.

    Rewrite the user question to improve retrieval from a knowledge base.
    Make it more specific and semantically rich.

    Question:
    {question}
    """)

    chain = prompt | llm

    rewritten = chain.invoke({
        "question": state["question"]
    }).content
    print("Rewritten query:", rewritten)
    return {"rewritten_question": rewritten}

# Retrieval

def retrieve(state: AgentState):

    query = state["rewritten_question"]

    docs = retriever.invoke(query)
    print("Retrieved docs:", docs)
    return {"documents": docs}

# Relevance Grader

def grade_documents(state: AgentState):

    question = state["question"]
    docs = state["documents"]

    context = "\n\n".join([d.page_content for d in docs])

    prompt = ChatPromptTemplate.from_template("""
    You are a strict relevance evaluator.

    Determine if the retrieved context is sufficient to answer the question.

    Question:
    {question}

    Context:
    {context}

    Respond ONLY with:
    relevant OR not relevant
    """)

    chain = prompt | llm

    result = chain.invoke({
        "question": question,
        "context": context
    }).content.strip().lower()
    print("Grade results:", result)
    return {"relevance": result}

# Answer Generation

def generate(state: AgentState):

    context = "\n\n".join([d.page_content for d in state["documents"]])

    prompt = ChatPromptTemplate.from_template("""
    You are an expert AI system designer.

    Answer the question using ONLY the context below.

    Context:
    {context}

    Question:
    {question}
    """)

    chain = prompt | llm

    answer = chain.invoke({
        "context": context,
        "question": state["question"]
    }).content
    
    return {"generation": answer}

# Decision Logic

def decide(state: AgentState):

    if state["relevance"] == "relevant":
        return "generate"

    if state.get("retry_count", 0) >= 2:
        return "generate"
    print("decision:"rewrite)
    return "rewrite"

# Retry Tracker

def retry_increment(state: AgentState):

    return {"retry_count": state.get("retry_count", 0) + 1}

# Agentic RAG Workflow

graph = StateGraph(AgentState)

graph.add_node("rewrite", rewrite_query)
graph.add_node("retrieve", retrieve)
graph.add_node("grade", grade_documents)
graph.add_node("generate", generate)
graph.add_node("retry", retry_increment)

graph.set_entry_point("rewrite")

graph.add_edge("rewrite", "retrieve")
graph.add_edge("retrieve", "grade")

graph.add_conditional_edges(
    "grade",
    decide,
    {
        "rewrite": "retry",
        "generate": "generate"
    }
)

graph.add_edge("retry", "rewrite")
graph.add_edge("generate", END)

app = graph.compile()

# sample query
result = app.invoke({
    "question": """
    Why do production RAG systems fail when dealing with multi-domain documents,
    and how does agentic reasoning improve retrieval quality?
    """,
    "retry_count": 0
})

# final answer
print(result["generation"])