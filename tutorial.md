# Fully Offline Corporate Agentic RAG Coding Assistant for Abaqus

This tutorial explains how to build and run a fully secure, offline Agentic Retrieval-Augmented Generation (RAG) system using your company's internal Abaqus Python Scripting PDF documentation.

## Why this Architecture?
When dealing with sensitive corporate code and documentation, sending data to external APIs (like OpenAI) is often a security risk. This system is designed to run **100% locally** on your machine or an internal company server.
* **LLM:** `qwen2.5-coder:7b` via [Ollama](https://ollama.com/) (Generates code and uses tools autonomously).
* **Embeddings:** `nomic-embed-text` via Ollama (Turns your PDFs into searchable vector representations locally).
* **Vector Database:** [ChromaDB](https://www.trychroma.com/) (Stores the embeddings on disk).
* **PDF Parser:** [Docling](https://docling-project.github.io/docling/) (Advanced PDF parsing that understands layouts, tables, and code snippets).
* **Framework:** [LangChain Agents](https://www.langchain.com/) (Orchestrates tools to gather context intelligently).

---

## Step 1: Install Ollama
Ollama is a tool that allows you to run large language models locally.
1. Download and install Ollama from [https://ollama.com/download](https://ollama.com/download).
2. Start the Ollama application.

## Step 2: Pull the Required Models
Open your terminal or command prompt and run the following commands to download the models. These models will run locally, so downloading them might take a few minutes depending on your internet connection.

Pull the **Large Language Model (LLM)** for coding and tool calling:
```bash
ollama run qwen2.5-coder:7b
(Once it drops you into a chat prompt, you can type /bye to exit. The model is now saved locally).

Pull the Embedding Model:

ollama pull nomic-embed-text
Step 3: Install Python Dependencies
Ensure you have Python 3.9+ installed. It is recommended to create a virtual environment first. Note: Docling may require a few gigabytes of space for its underlying OCR and layout models.

Navigate to this repository's folder in your terminal and install the required libraries:

# Create a virtual environment (optional but recommended)
py -3.11 -m venv venv 
source venv/bin/activate  # On Windows, use 
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
`venv\Scripts\activate`

# Install requirements
pip install -r requirements.txt
Step 4: Add Your Documentation Structure
Gather the PDF documentation you want the AI to read (e.g., Abaqus Python Scripting API specs, Examples).
To take full advantage of Hierarchical Indexing, structure your docs/ folder like this:
docs/
├── api/
│   ├── Abaqus_Scripting_Reference.pdf
│   └── Another_API_Doc.pdf
├── examples/
│   └── Abaqus_Scripting_Examples.pdf
└── general/
    └── Concepts_Overview.pdf
(Note: The first time you run the script, it will read these PDFs using Docling, tag them with metadata based on their folder names, and save the embeddings into chroma_db/. Future runs will bypass ingestion and load instantly.)

Step 5: Run the Assistant
You can run the assistant in two ways:

Interactive Mode
Run the script without any arguments to start an interactive chat session:

python rag_code_assistant.py
Wait for the models to load and the database to initialize. Once ready, you can type your questions. For example:

Ask a question based on your docs: How do I find the maximum deformation in my model using Abaqus Python Scripting?

Single Query Mode
If you just want to ask a single question from the terminal (useful for scripts or quick checks):

python rag_code_assistant.py "Write a Python script that finds all the nodes in a specific element set."
How It Works (Advanced Techniques Implemented)
If you look inside rag_code_assistant.py, you will see several advanced RAG and Agentic features:

Docling Parser: Instead of simple text extraction, Docling understands the structure of PDFs, preserving function signatures and tables.
Metadata Tagging: Documents are tagged with category="api" or category="examples" based on their folder.
Maximum Marginal Relevance (MMR): During retrieval, the system prioritizes diversity. It won't just pull the same paragraph 5 times; it will try to pull different relevant sections.
Agentic Tool Calling: Instead of a single, naive search, the system is an Agent with three tools:
search_abaqus_api: Searches ONLY chunks tagged as 'api' to find exact function definitions and optional parameters.
search_abaqus_examples: Searches ONLY chunks tagged as 'examples' to find idiomatic, performant ways to solve problems (rather than raw loops).
search_abaqus_docs: A general search across everything.
Advanced Prompt Engineering: The LLM is instructed to use its own expertise when the docs are insufficient, always include necessary imports (from abaqus import *), and pay close attention to optional parameters.





High-Level Architecture (How the Code Works)
If you look inside rag_code_assistant.py, the system operates in two main phases: Ingestion and Agent Orchestration.

1. Document Ingestion & Storage (build_or_load_vector_db)
When the script starts, it looks for an existing vector database (chroma_db/). If it doesn't exist, it processes your PDFs:

Parsing: It walks through the docs/ folder. It uses Docling (an advanced vision-based parser) to read the PDFs. Docling is vastly superior to standard text extractors because it understands document layouts, preserving code blocks, function signatures, and tables.
Metadata Tagging: As it reads files, it tags the text chunks with a category based on the folder they came from (e.g., api, examples, general).
Chunking & Embedding: It splits the large text into smaller chunks (1500 characters) and uses Ollama's nomic-embed-text to turn those chunks into dense mathematical vectors (embeddings).
Storage: It saves these vectors to disk using ChromaDB so that future runs start instantly.
2. LangGraph Agent Orchestration (create_agent)
Instead of a simple RAG system (which blindly shoves the top 5 search results into the prompt), this code uses LangGraph to build a ReAct (Reasoning and Acting) Agent. The Agent is "smart" and can choose which tools to use before generating code.

Tool Creation: We create three distinct search tools from our database:
search_abaqus_api: Only searches chunks tagged as 'api' using Maximum Marginal Relevance (MMR) to ensure the results are diverse (e.g., getting the function definition and its parameter descriptions instead of 5 identical paragraphs).
search_abaqus_examples: Only searches chunks tagged as 'examples' to find idiomatic code snippets.
search_abaqus_docs: A general search across everything.
The Prompt: The System Prompt acts as the "brain". It explicitly instructs qwen2.5-coder:7b to prioritize the examples tool to avoid writing slow, manual loops, to check for optional parameters in the API docs, and to always include necessary import statements.
Execution Loop: When you ask a question, the Agent thinks: "I need to find how to get maximum deformation. First, let me call search_abaqus_examples to see if there is a built-in way." It reads the results, and if it needs more info (like the exact parameters of a function it found), it might call search_abaqus_api. Once it is satisfied with the context, it generates the final Python code.
