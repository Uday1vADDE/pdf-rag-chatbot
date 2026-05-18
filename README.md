# Chat with your PDF 📄🤖

A RAG (Retrieval Augmented Generation) powered web app that lets you 
chat with any PDF document. Instead of relying on AI hallucinations, 
answers come directly from your uploaded document.

---

## What it does
Upload any PDF and ask questions about it. The app finds the most 
relevant parts of your document and uses an LLM to give you a clean, 
conversational answer — grounded in your actual content.

---

## How it Works — The RAG Pipeline

**Step 1 — PDF Loading**
PyPDF loads the uploaded PDF and extracts plain text from it.

**Step 2 — Chunking**
The text is split into smaller chunks (1000 characters each) with 
200 character overlap so no information falls between chunks.

**Step 3 — Embeddings**
Each chunk is converted into a vector (numbers that represent meaning) 
using Google Gemini's embedding model.

**Step 4 — Vector Storage**
All vectors are stored in ChromaDB — a local vector database optimized 
for similarity search.

**Step 5 — User Query**
When user asks a question, the query is also converted to a vector 
and compared with all stored vectors using cosine similarity.

**Step 6 — Retrieval**
Top 3 most similar chunks are retrieved from ChromaDB.

**Step 7 — Generation**
Retrieved chunks + user question are sent to Groq (Llama 3.3) with 
instructions to answer ONLY from the provided context.

---

## Why No `chat` Object in Session State?
In a normal chatbot, previous messages matter — so we store the full 
chat history and send it to the LLM every time.

In RAG, each question is independent. Context comes from the PDF chunks 
— not from previous messages. So we only use a `messages` list for 
displaying chat bubbles on screen, not for AI memory.

---

## Bugs I Faced and Fixed

**Bug 1 — Old chat showing after new file upload**
When a new PDF was uploaded, old chat messages were still visible.
Fix → Clear `messages` list in session_state when new file is detected.

**Bug 2 — Getting answers from wrong PDF**
Even after popping vectorstore from session_state, answers from the 
old PDF were still coming. 

Root cause → ChromaDB uses a default collection name `"langchain"`. 
Popping vectorstore from session_state only removes the Python reference 
— the actual data in ChromaDB still exists. So new PDF chunks were 
being added ON TOP of old ones!

Fix → Call `delete_collection()` before processing a new PDF. This 
wipes ChromaDB's actual memory, not just the Python reference.

---

## Tech Stack
- **PyPDF** — extract text from PDF
- **LangChain** — RAG pipeline framework
- **Google Gemini** — embedding model (text → vectors)
- **ChromaDB** — local vector database
- **Groq (Llama 3.3-70b)** — LLM for answer generation
- **Streamlit** — web interface
- **python-dotenv** — secure API key management

---

## Run Locally

**Step 1 — Clone the repo**
```bash
git clone https://github.com/Uday1vADDE/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

**Step 2 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 3 — Create .env file**
GEMINI_API_KEY=your-gemini-api-key-here
GROQ_API_KEY=your-groq-api-key-here

**Step 4 — Run the app**
```bash
streamlit run rag_app.py
```

---

## API Keys
- Gemini API (free) → https://aistudio.google.com
- Groq API (free) → https://console.groq.com

---

## What I Learned
- How RAG pipeline works end to end
- Difference between vector search and keyword search
- Why embeddings capture meaning not just words
- How ChromaDB stores and searches vectors
- Importance of session state management in Streamlit
- How to debug API quota issues
- Securing API keys with .env files
