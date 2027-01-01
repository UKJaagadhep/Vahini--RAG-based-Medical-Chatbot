# Vahini: RAG-based Medical Chatbot

Vahini is an end-to-end medical chatbot that uses retrieval-augmented generation to answer questions from a medical PDF. It connects document processing, vector search, LangChain, Meta Llama 2, and a Flask interface in one focused project.

## Overview

The chatbot retrieves relevant passages from `data/Medical_book.pdf` and uses those passages as context for a locally running Llama 2 model. This approach grounds generated answers in the supplied source document instead of relying only on the model's pretrained knowledge.

```text
Medical PDF
     │
     ▼
PDF loading and text extraction
     │
     ▼
Recursive text chunking
     │
     ▼
MiniLM embeddings
     │
     ▼
Pinecone vector index
     │
     ▼
Top-k semantic retrieval
     │
     ▼
LangChain RetrievalQA
     │
     ▼
Llama 2 generated response
     │
     ▼
Flask chat interface
```

## Features

- Loads PDF sources from the `data/` directory
- Splits documents into 500-character chunks with 20-character overlap
- Generates 384-dimensional embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Stores document vectors in a Pinecone serverless index
- Retrieves the two most relevant document chunks per question
- Builds a context-aware prompt with LangChain `RetrievalQA`
- Runs quantized Llama 2 locally through `CTransformers`
- Provides a browser chat UI built with Flask and Bootstrap

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.8 |
| Web framework | Flask |
| RAG framework | LangChain |
| Vector database | Pinecone |
| Embeddings | Sentence Transformers - `all-MiniLM-L6-v2` |
| Language model | Meta Llama 2 7B Chat |
| Local model runtime | CTransformers / GGML |
| Document loader | PyPDF |
| Frontend | HTML, CSS, Bootstrap, jQuery |

## Project Structure

```text
.
├── app.py                       # Flask application and RetrievalQA chain
├── store_index.py               # Pinecone index and vector ingestion setup
├── data/
│   └── Medical_book.pdf         # Source document for retrieval
├── src/
│   ├── helper.py                # PDF loading, splitting, and embeddings
│   └── prompt.py                # RAG prompt template
├── templates/
│   └── chat.html                # Chat interface
├── static/
│   └── style.css                # Chat interface styles
├── colab_notebooks/
│   ├── TRIAL.ipynb              # End-to-end RAG development experiment
│   └── trials.ipynb             # Retrieval and troubleshooting experiment
├── requirements.txt             # Python dependencies
├── setup.py                     # Local package setup
├── intructions.txt              # Original setup guide
└── model_download_instruction.txt
```

## Colab Notebooks

The `colab_notebooks/` directory contains the two experimental notebooks used while building and validating the chatbot.

Together, they cover the complete development workflow:

- Downloading and preparing the Llama 2 7B Chat GGML model
- Installing and configuring LangChain, Pinecone, Sentence Transformers, and Llama runtime dependencies
- Loading the medical PDF with `PyPDFLoader`
- Splitting document text into chunks of 500 characters with 20-character overlap
- Creating 384-dimensional MiniLM embeddings
- Creating a Pinecone serverless index named `medical-bot`
- Storing vectors in the `medical` namespace
- Running similarity queries against the indexed document
- Configuring the RAG prompt and `RetrievalQA` chain
- Testing retrieved context and generated responses
- Debugging model loading, embedding, retrieval, and Llama generation behavior

**TRIAL.ipynb** is the broader end-to-end experiment, while **trials.ipynb** contains focused setup and troubleshooting steps for PDF loading, embeddings, Pinecone access, retrieval, and prompting.

## How It Works

1. `store_index.py` loads PDF files from `data/`.
2. `src/helper.py` splits the PDF text into overlapping chunks.
3. `all-MiniLM-L6-v2` converts each chunk into a vector embedding.
4. Pinecone stores the embeddings in the `medical-bot` index.
5. `app.py` loads the existing index and turns questions into retrieval queries.
6. LangChain retrieves the two most relevant chunks and inserts them into `src/prompt.py`.
7. The quantized Llama 2 model generates a response using the retrieved context.
8. Flask returns the answer to the browser chat interface.

## Configuration

The current project defaults are defined across `app.py`, `store_index.py`, and `src/helper.py`.

| Setting | Value |
|---|---|
| Pinecone index | `medical-bot` |
| Pinecone namespace | `medical` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector dimensions | `384` |
| Similarity metric | Cosine |
| Chunk size | `500` |
| Chunk overlap | `20` |
| Retrieved documents | `2` |
| Maximum new tokens | `512` |
| Temperature | `0.8` |
| Chain type | `stuff` |

## Requirements

- Python 3.8
- Conda or another Python virtual environment
- A Pinecone account and API key
- A compatible quantized Llama 2 GGML model
- Internet access for packages, embeddings, and Pinecone
- Enough memory and storage to run the local model

## Setup

### 1. Create the environment

```bash
conda create -n mchatbot python=3.8 -y
conda activate mchatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Pinecone

Create a `.env` file in the project root:

```dotenv
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_API_ENV=your_pinecone_environment
```

The application reads `PINECONE_API_KEY` from this file.

### 4. Add the Llama 2 model

Place the quantized Llama 2 7B Chat GGML model in the expected location:

```text
model/llama-2-7b-chat.ggmlv3.q4_0.bin
```

The model binary is not included in this repository.

## Build the Vector Index

Run the indexing script when setting up the project or after changing the source PDFs:

```bash
python store_index.py
```

The script creates the Pinecone index when it does not already exist, loads the PDF text, creates embeddings, and uploads the document chunks.

## Run the Chatbot

Start the Flask server:

```bash
python app.py
```

Open `http://localhost:8080` in a browser.
