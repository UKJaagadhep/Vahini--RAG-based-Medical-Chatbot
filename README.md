# Vahini - RAG-based Medical Chatbot

Vahini is an educational medical question-answering chatbot built with a retrieval-augmented generation (RAG) pipeline. It combines PDF document retrieval, Pinecone vector search, LangChain, and Meta Llama 2 in a Flask web interface.

> **Educational use only:** Vahini is not a medical device and should not be used for diagnosis, treatment decisions, or emergency care.

## Technology

![Python](https://img.shields.io/badge/Python-3.8-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Llama 2](https://img.shields.io/badge/Meta-Llama%202-purple)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20DB-orange)
![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey)

## Overview

The chatbot answers questions from the content in `data/Medical_book.pdf` instead of relying only on the language model's pretrained knowledge.

```text
PDF document
     │
     ▼
Recursive text splitting
     │
     ▼
MiniLM sentence embeddings
     │
     ▼
Pinecone vector index
     │
     ▼
Semantic document retrieval
     │
     ▼
LangChain RetrievalQA
     │
     ▼
Quantized Llama 2 response
```

## Key Features

- Extracts text from medical PDF documents
- Splits source material into overlapping 500-character chunks
- Generates 384-dimensional embeddings with `all-MiniLM-L6-v2`
- Stores and retrieves vectors through Pinecone
- Returns answers grounded in the retrieved context
- Runs a quantized Llama 2 7B Chat model locally
- Provides a Bootstrap-based chat interface through Flask

## Project Structure

```text
.
├── app.py                       # Flask routes and RAG chain
├── store_index.py               # Pinecone index creation and ingestion
├── data/
│   └── Medical_book.pdf         # Medical source document
├── src/
│   ├── helper.py                # PDF loading, chunking, and embeddings
│   └── prompt.py                # Retrieval-augmented prompt
├── templates/
│   └── chat.html                # Chat UI
├── static/
│   └── style.css                # Chat UI styles
├── colab_notebooks/
│   ├── TRIAL.ipynb              # Complete end-to-end development experiment
│   └── trials.ipynb             # Retrieval and troubleshooting experiments
├── requirements.txt
├── setup.py
├── intructions.txt
└── model_download_instruction.txt
```

## Notebook Explorations

The Colab notebooks document the project's experimentation and development process:

### `TRIAL.ipynb`

This is the main end-to-end notebook. It demonstrates the complete RAG workflow, including:

- Downloading the Llama 2 7B Chat GGML model
- Installing and importing Llama CPP dependencies
- Loading and splitting PDF content
- Creating Sentence Transformer embeddings
- Creating a Pinecone serverless index
- Storing document vectors under the `medical` namespace
- Running similarity queries
- Configuring a `RetrievalQA` LangChain pipeline
- Generating answers with the local Llama 2 model

### `trials.ipynb`

This notebook is a smaller development and debugging experiment. It covers:

- Loading PDF documents with `PyPDFLoader`
- Testing 500-character text chunks with 20-character overlap
- Generating embeddings with `all-MiniLM-L6-v2`
- Creating and querying a Pinecone index
- Loading an existing index
- Connecting retrieved documents to `RetrievalQA`
- Capturing output and runtime behavior while testing the chatbot chain

## Requirements

- Python 3.8
- Conda or another Python virtual environment
- A Pinecone account and API key
- A compatible quantized Llama 2 GGML model
- Internet access for dependencies, embeddings, and Pinecone
- Sufficient disk space and memory for the model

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

The application currently reads `PINECONE_API_KEY`.

### 4. Add the Llama 2 model

Download a quantized Llama 2 7B Chat model that supports the configured `llama` model type and place it at:

```text
model/llama-2-7b-chat.ggmlv3.q4_0.bin
```

The model binary is not included in this repository.

## Build the Vector Index

```bash
python store_index.py
```

This script loads PDFs from `data/`, creates text chunks, generates embeddings, and stores them in the Pinecone `medical-bot` index.

The current configuration uses:

| Setting | Value |
|---|---|
| Index name | `medical-bot` |
| Namespace | `medical` |
| Embedding model | `all-MiniLM-L6-v2` |
| Vector dimensions | `384` |
| Similarity metric | Cosine |
| Chunk size | `500` |
| Chunk overlap | `20` |

## Run the Application

```bash
python app.py
```

Open `http://localhost:8080` in a browser.

## How the RAG Chain Works

1. The PDF is loaded and split into overlapping text chunks.
2. The chunks are converted into dense vectors by a Sentence Transformer model.
3. Pinecone stores and indexes those vectors.
4. The user's question is embedded and matched against the index.
5. The strongest matching chunks are selected.
6. LangChain combines the retrieved context and question in a prompt.
7. The Llama 2 model generates a response using that context.

## Configuration

The main runtime settings are defined in `app.py`:

| Setting | Current value |
|---|---|
| Retrieved documents | `2` |
| Maximum new tokens | `512` |
| Temperature | `0.8` |
| Chain type | `stuff` |
| Model type | `llama` |
