# Vahini - RAG-based Medical Chatbot

Vahini is a retrieval-augmented generation (RAG) medical chatbot that answers questions using a local collection of medical content. It combines PDF document loading, text chunking, sentence-transformer embeddings, Pinecone vector search, LangChain, Meta Llama 2, and a Flask web interface.

> **Medical disclaimer:** This project is for educational and demonstration purposes only. It is not a medical device and must not be used for diagnosis, treatment decisions, or emergency care. Always consult a qualified healthcare professional for medical advice.

## Features

- Loads PDF documents from the `data/` directory
- Splits documents into retrievable text chunks
- Generates vector embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Stores and retrieves embeddings from a Pinecone serverless index
- Uses LangChain `RetrievalQA` with the retrieved context
- Generates answers locally with a quantized Llama 2 Chat GGML model
- Provides a responsive Flask and Bootstrap chat interface

## How It Works

```text
Medical PDF
    |
    v
PyPDFLoader
    |
    v
Recursive text splitting
    |
    v
MiniLM embeddings
    |
    v
Pinecone vector index
    |
    v
Similarity search for the user's question
    |
    v
LangChain RetrievalQA prompt
    |
    v
Local Llama 2 model
    |
    v
Flask chat response
```

1. `store_index.py` loads the PDF in `data/`.
2. `src/helper.py` splits the document into 500-character chunks with 20-character overlap.
3. Each chunk is converted into a 384-dimensional embedding.
4. The embeddings are stored in the Pinecone index `medical-bot`.
5. `app.py` retrieves the two most relevant chunks for each question.
6. A prompt combines those chunks with the question and sends it to Llama 2.
7. The answer is rendered in the browser through the Flask chat endpoint.

## Project Structure

```text
.
├── app.py                       # Flask application and RetrievalQA chain
├── store_index.py               # Builds the Pinecone vector index
├── data/
│   └── Medical_book.pdf         # Source document used for retrieval
├── src/
│   ├── helper.py                # PDF loading, splitting, and embeddings
│   └── prompt.py                # RAG answer prompt
├── templates/
│   └── chat.html                # Browser chat interface
├── static/
│   └── style.css                # Chat interface styles
├── colab_notebooks/
│   ├── TRIAL.ipynb              # Development and indexing experiment
│   └── trials.ipynb             # Prompting and retrieval trials
├── requirements.txt             # Python dependencies
├── setup.py                     # Local package setup
├── intructions.txt              # Original setup instructions
└── model_download_instruction.txt
```

## Requirements

- Python 3.8
- Conda or another Python virtual-environment manager
- A Pinecone account and API key
- A Llama 2 GGML model in GGUF/GGML binary format
- Internet access for package installation, model downloading, and embedding/Pinecone use
- Enough memory and storage to run the local model

## Installation

### 1. Create a virtual environment

```bash
conda create -n mchatbot python=3.8 -y
conda activate mchatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The dependency list includes LangChain, Pinecone, Flask, PyPDF, Sentence Transformers, CTransformers, and local package support.

### 3. Configure Pinecone

Create a `.env` file in the repository root:

```dotenv
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_API_ENV=your_pinecone_environment
```

The current implementation reads `PINECONE_API_KEY`. `PINECONE_API_ENV` is not currently used directly by the application.

### 4. Download the Llama 2 model

The application expects this file:

```text
model/llama-2-7b-chat.ggmlv3.q4_0.bin
```

Download the quantized Llama 2 7B Chat GGML model from TheBloke's Hugging Face model repository, then create a `model/` directory and place the binary inside it.

Only use a model whose license and usage terms permit your intended use.

## Build the Vector Index

Run the indexing script once, or again whenever `data/` changes:

```bash
python store_index.py
```

This script:

- Loads `*.pdf` files from `data/`
- Creates or reuses the `medical-bot` serverless index
- Uses cosine similarity
- Creates embeddings with 384 dimensions
- Writes documents to the `medical` namespace

The index is created in AWS `us-east-1` in the current code.

## Run the Chatbot

Start the Flask server:

```bash
python app.py
```

Open:

```text
http://localhost:8080
```

The server listens on `0.0.0.0:8080`.

## Configuration

The main configurable values are located in `app.py` and `store_index.py`:

| Setting | Current value | Purpose |
|---|---|---|
| Pinecone index | `medical-bot` | Stores document vectors |
| Namespace | `medical` | Separates this project's vectors |
| Embedding model | `all-MiniLM-L6-v2` | Converts text to vectors |
| Chunk size | `500` | Maximum text chunk size |
| Chunk overlap | `20` | Text overlap between chunks |
| Retrieval count | `2` | Chunks supplied to Llama 2 |
| Maximum new tokens | `512` | Generation length limit |
| Temperature | `0.8` | Answer randomness |
| Llama model | `llama-2-7b-chat.ggmlv3.q4_0.bin` | Local GGML model |

## Example Questions

```text
What are the common symptoms described in the document?
Summarize the information about hypertension.
What does the source say about diabetes management?
```

Answers are constrained by a prompt that instructs the model to say "I don't know" instead of inventing an answer when the context is insufficient.

## Troubleshooting

### The model file is missing

Create `model/` and place `llama-2-7b-chat.ggmlv3.q4_0.bin` in it. The repository does not include the model binary because of its size and licensing requirements.

### Pinecone index errors

Verify that:

- `PINECONE_API_KEY` is set in `.env`
- Your account permits serverless index creation in AWS `us-east-1`
- An index named `medical-bot` uses 384 dimensions and cosine similarity

### Import errors with LangChain or Pinecone

The code uses older LangChain package paths alongside newer Pinecone packages. Install the versions listed in `requirements.txt` in a fresh Python 3.8 environment. Dependency versions may require updating if package APIs have changed.

### The chatbot starts but answers incorrectly

- Confirm that `store_index.py` completed successfully
- Verify that `Medical_book.pdf` contains extractable text
- Try indexing again after adding or replacing PDFs
- Check that application retrieval and indexing use the same namespace

## Known Implementation Notes

- The indexing script stores vectors in the `medical` namespace, but `app.py` opens the index without explicitly selecting that namespace.
- The application does not expose source PDF pages or document names in the returned chat message.
- The Flask UI uses external Bootstrap, Font Awesome, jQuery, and image assets.
- Flask debug mode is enabled in `app.py`; disable it for production use.
- Chat input should be escaped before being inserted into HTML to prevent XSS.
- The service should not be deployed as a public medical assistant without authentication, rate limiting, monitoring, secure secret management, and a production WSGI server.

## Security and Privacy

Do not commit API keys or model credentials. Keep `.env` out of version control. Medical questions may contain sensitive personal data, so use appropriate data handling, logging, retention, and access controls before using the application with real users.
