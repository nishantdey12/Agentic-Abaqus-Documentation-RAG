import os
import argparse
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import create_retriever_tool
from langchain.agents import create_agent
from langchain_core.documents import Document

try:
    from langchain_docling.loader import DoclingLoader
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False
    print("Warning: langchain-docling not found. Falling back to PyPDFLoader.")

# --- Configuration ---
DOCS_DIR = "docs"
CHROMA_PATH = "chroma_db"
LLM_MODEL = "qwen2.5-coder:7b"
EMBEDDING_MODEL = "nomic-embed-text"


def load_documents_with_metadata(docs_dir):
    """
    Crawls the `docs_dir` and loads PDFs using Docling (or PyPDF as fallback).
    Assigns metadata based on the folder structure (e.g., 'api', 'examples').
    """
    documents = []
    
    # Walk through the directory to find PDFs and determine their "category" based on subfolder
    for root, _, files in os.walk(docs_dir):
        for file in files:
            if file.lower().endswith(".pdf"):
                file_path = os.path.join(root, file)
                
                # Determine category based on the immediate parent folder name
                # If it's directly in docs/, category is 'general'
                rel_path = os.path.relpath(root, docs_dir)
                category = "general" if rel_path == "." else rel_path.split(os.sep)[0]
                
                print(f"Loading '{file}' as category: [{category}]...")
                
                if DOCLING_AVAILABLE:
                    # Use Docling for superior parsing (handles tables, layouts, etc.)
                    try:
                        loader = DoclingLoader(file_path=file_path)
                        # Docling yields docs; we attach metadata
                        for doc in loader.load():
                            doc.metadata["category"] = category
                            doc.metadata["source"] = file_path
                            documents.append(doc)
                    except Exception as e:
                        print(f"Docling failed to load {file_path}: {e}")
                else:
                    # Fallback to PyPDF
                    from langchain_community.document_loaders import PyPDFLoader
                    loader = PyPDFLoader(file_path)
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata["category"] = category
                    documents.extend(docs)
                    
    return documents


def build_or_load_vector_db():
    """
    Loads documents, splits them, and stores them in ChromaDB.
    """
    print(f"Loading embedding model: {EMBEDDING_MODEL} (via Ollama)...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if os.path.exists(CHROMA_PATH) and os.listdir(CHROMA_PATH):
        print(f"Loading existing vector database from {CHROMA_PATH}...")
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
        return db

    print(f"Loading PDFs from {DOCS_DIR} with metadata tagging...")
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        
    documents = load_documents_with_metadata(DOCS_DIR)

    if not documents:
        raise ValueError(
            f"No PDF documents found in the '{DOCS_DIR}' directory. "
            f"Please add some PDFs into folders like docs/api/ or docs/examples/."
        )

    print(f"Loaded {len(documents)} pages. Splitting text...")
    
    # We use a slightly larger chunk size to preserve code blocks and function signatures better
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")

    print(f"Creating vector database and embedding chunks. This might take a while...")
    db = Chroma.from_documents(
        chunks, 
        embeddings, 
        persist_directory=CHROMA_PATH
    )
    print(f"Vector database created at {CHROMA_PATH}.")
    return db


def create_my_agent(db):
    """
    Sets up an Agentic RAG system using qwen2.5-coder tool calling capabilities.
    """
    # 1. Create specialized retrievers using Maximum Marginal Relevance (MMR)
    # MMR ensures we get diverse results (e.g., both the API definition AND an example)
    
    # General Search Tool (MMR enabled)
    general_retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20}
    )
    search_all_docs_tool = create_retriever_tool(
        general_retriever,
        "search_abaqus_docs",
        "Searches the general Abaqus Python Scripting documentation. Use this to find concepts, examples, or general information."
    )
    
    # API Specific Search Tool (Metadata filtering + MMR)
    # This tool ONLY searches chunks that were in the `docs/api/` folder.
    api_retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3, 
            "fetch_k": 10,
            "filter": {"category": "api"} # Requires Chroma DB filter support
        }
    )
    search_api_docs_tool = create_retriever_tool(
        api_retriever,
        "search_abaqus_api",
        "Searches ONLY the Abaqus API reference documentation. Use this to lookup exact function signatures, available classes, methods, and parameters."
    )
    
    # Example Specific Search Tool (Metadata filtering)
    example_retriever = db.as_retriever(
        search_type="similarity", # Just get the closest example
        search_kwargs={
            "k": 3,
            "filter": {"category": "examples"}
        }
    )
    search_examples_tool = create_retriever_tool(
        example_retriever,
        "search_abaqus_examples",
        "Searches ONLY the Abaqus examples documentation. Use this to find practical code snippets and working examples of how to achieve specific tasks."
    )

    tools = [search_all_docs_tool, search_api_docs_tool, search_examples_tool]

    print(f"Loading LLM model: {LLM_MODEL} (via Ollama)...")
    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    # Define a robust system prompt with specific instructions for code generation
    system_prompt = """You are an expert Abaqus Python Scripting engineer and coding assistant.
Your goal is to write functional, correct, and efficient Python code to accomplish the user's request.

Instructions:
1. USE YOUR TOOLS: You have tools to search the API documentation, the Examples documentation, and general docs. ALWAYS use them to gather context before writing code.
2. PRIORITIZE EXAMPLES: When writing scripts (e.g., finding maximum deformation), favor using built-in Abaqus functions or methods shown in the 'examples' documentation over manual iterations (like looping over all nodes), as direct functions are much faster and idiomatic.
3. USE YOUR EXPERTISE: You are an expert. Combine the context retrieved from the tools with your own deep understanding of Python and Abaqus to write the best possible solution. 
4. INCLUDES/IMPORTS: Always ensure that your code includes the necessary import statements 
5. OPTIONAL PARAMETERS: When looking up API definitions, carefully check for optional parameters. If they are relevant to making the user's code more robust, include and explain them.
6. Provide the final output as clean Python code. 
"""

    # Create the ReAct agent using langgraph (the modern replacement for create_tool_calling_agent)
    agent_executor = create_agent(
        model=llm,
        tools=tools,
        state_modifier=system_prompt
    )

    return agent_executor


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG Coding Assistant using Ollama")
    parser.add_argument(
        "query", 
        type=str, 
        nargs="?", 
        help="The question or coding prompt you want to ask."
    )
    args = parser.parse_args()

    try:
        # 1. Initialize Vector Database
        db = build_or_load_vector_db()

        # 2. Build the Agent
        agent_executor = create_agent(db)

        # 3. Handle queries
        if args.query:
            print(f"\nQuerying: {args.query}\n")
            print("-" * 50)
            result = agent_executor.invoke({"messages": [("user", args.query)]})
            print("\nFinal Answer:\n", result["messages"][-1].content)
            print("-" * 50)
        else:
            print("\n" + "=" * 50)
            print(f"Agentic RAG Coding Assistant Initialized.")
            print(f"Using LLM: {LLM_MODEL} | Embeddings: {EMBEDDING_MODEL}")
            print(f"Docling Parser Available: {DOCLING_AVAILABLE}")
            print("Type 'exit' or 'quit' to stop.")
            print("=" * 50)

            while True:
                user_query = input("\nAsk a question or request a script: ")
                if user_query.lower() in ['exit', 'quit']:
                    break
                if not user_query.strip():
                    continue
                
                print("\nAssistant is thinking and searching tools...\n")
                result = agent_executor.invoke({"messages": [("user", user_query)]})
                print("\nAssistant:\n")
                print(result["messages"][-1].content)
                print("\n")

    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please check the TUTORIAL.md to ensure Ollama is running and models are pulled.")


if __name__ == "__main__":
    main()