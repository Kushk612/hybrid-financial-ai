# 💰 Financial AI Intelligence System (Hybrid RAG + DataFrame)

---

## 🚀 Overview

This project is an AI-powered financial analysis system that:

- Processes financial documents (CSV/PDF)
- Converts them into embeddings
- Stores them in a vector database (FAISS)
- Uses a local LLM to answer queries
- Performs **accurate financial calculations using structured data**

👉 Built using **FastAPI + Hybrid AI (DataFrame + RAG) + LLM**

---

# 🧠 Features

- 📄 Upload financial files (CSV / PDF)
- 🔍 Semantic search using embeddings (FAISS)
- 🤖 AI-powered Q&A (RAG pipeline)
- 🧮 Deterministic financial calculations (via Pandas)
- 🧠 Hybrid AI (DataFrame + RAG)
- 🔁 Smart fallback (structured → semantic)
- 🧾 Context-aware responses with sources
- 💾 Persistent vector storage (data survives restart)

---

# 🧠 Hybrid AI Architecture (Core Innovation)

This system is **not just RAG** — it combines:

👉 **Deterministic computation + LLM reasoning**

---

## ⚡ Architecture Flow

```
User Query
   ↓
Smart Query Engine (DataFrame Layer)
   ↓
   ├── ✅ If calculable → Direct Answer (FAST + ACCURATE)
   └── ❌ If not → Fallback to RAG
                         ↓
                Semantic Retrieval (FAISS)
                         ↓
                LLM Reasoning (Ollama)
```

---

## 🧩 Components Explained

### 🧮 DataFrame Engine (Deterministic Layer)

- Handles structured queries:
  - sum, avg, max, filters

- Executes real calculations using Pandas
- Ensures **100% numerical accuracy**
- Example:
  - “Total food spending” → computed directly

---

### 🔍 RAG Pipeline (Semantic Layer)

Used when:

- Query is vague
- Data doesn’t match exactly
- User uses natural language or typos

Steps:

1. Convert query → embedding
2. Retrieve relevant chunks (FAISS)
3. Generate answer via LLM

---

### 🔁 Smart Fallback System

If DataFrame fails:

- No matching data
- Invalid query plan
- Unsupported operation

👉 Automatically falls back to RAG

---

## 🎯 Why This Matters

| Approach                 | Problem                               |
| ------------------------ | ------------------------------------- |
| Only RAG                 | ❌ Hallucinations, wrong calculations |
| Only DataFrame           | ❌ Not flexible                       |
| ✅ Hybrid (this project) | ✔ Accurate + Flexible                 |

---

## 💡 Key Design Decisions

- DataFrame = **source of truth for calculations**
- FAISS = **semantic retrieval layer**
- LLM = **reasoning engine (not calculator)**

---

# 🧱 Tech Stack

- Backend: FastAPI
- Embeddings: sentence-transformers
- Vector DB: FAISS
- LLM: Ollama (`phi3:mini`, `tinyllama`)
- Data Processing: Pandas

---

# 🧠 Advanced System Design

## 🔍 Intelligent Chunking Strategy

- Row-level chunking for structured data
- Each transaction treated as an atomic unit
- Improves retrieval accuracy

---

## 🧹 Duplicate Handling

- Removes duplicate chunks before indexing
- Prevents repeated search results

---

## 🎯 Retrieval System

- Uses FAISS similarity search
- Returns top-k relevant chunks

---

## 🧠 Prompt Engineering

- Constrains model to:
  - Use only context
  - Avoid assumptions
  - Return numerical answers

---

## 🧠 Smart Query Engine

- Detects if query can be solved using structured data
- Uses LLM to generate execution plan (JSON)
- Executes plan on DataFrame
- Falls back to RAG when needed

---

## 💾 Persistent Storage

- FAISS index → `storage/faiss_index.bin`
- Documents → `storage/documents.json`
- Survives restarts

---

## ⚙️ Robust File Handling

- CSV → Pandas
- PDF → Text extraction
- Fallback:
  - `pypdf` (primary)
  - `pdfplumber` (fallback)

---

## 🛡️ Stability & Error Handling

Handles:

- Corrupted PDFs
- Encrypted files
- Empty datasets
- FAISS mismatch

---

## 🚀 Lightweight Model Support

- Supports low-RAM systems
- Example:
  - `tinyllama`
  - `phi3:mini`

---

# ⚙️ Setup Instructions

## 1️⃣ Clone Repo

```bash
git clone <your-repo-url>
cd financial-ai
```

---

## 2️⃣ Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

---

## 5️⃣ Start Ollama

```bash
ollama serve
```

---

## 6️⃣ Pull Model

```bash
ollama pull phi3:mini
```

(Use `tinyllama` for low RAM)

---

## ▶️ Run App

```bash
uvicorn app.main:app --reload
```

Open:
👉 http://127.0.0.1:8000/docs

---

# 📄 API Usage

## 📤 Upload File

**POST** `/upload`

Upload CSV or PDF

---

## 🔍 Query AI

**POST** `/query`

```json
{
  "question": "How much did I spend on food?"
}
```

---

## 💡 Example Response

```json
{
  "question": "How much did I spend on food?",
  "answer": "Total amount is 1050",
  "source": "dataframe"
}
```

---

# 📁 Project Structure

```
financial-ai/
│── app/
│   ├── main.py
│   ├── routes/
│   ├── services/
│   ├── utils/
│   └── models/
│
│── data/        # raw extracted files
│── storage/     # FAISS index + documents
│── requirements.txt
│── README.md
```

---

# ⚠️ Notes

- CSV works best for structured analysis
- PDF extraction may fail for scanned files
- DataFrame ensures accurate calculations
- RAG handles flexible queries
- System avoids LLM hallucination in math

---

# 🛠️ Additional Installations

## PDF Handling

```bash
pip install pypdf pdfplumber
```

---

## Data Processing

```bash
pip install pandas numpy
```

---

## Embeddings & Vector Search

```bash
pip install sentence-transformers faiss-cpu
```

---

## LLM Integration

```bash
pip install ollama
```

---

# ⚠️ Common Issues & Fixes

## ❌ Port Already in Use

```bash
pkill ollama
ollama serve
```

---

## ❌ Low Memory

```bash
ollama pull tinyllama
```

---

## ❌ FAISS Install Issue

```bash
pip install faiss-cpu --no-cache-dir
```

---

## ❌ PDF Errors

- Encrypted → cannot read
- Corrupted → extraction fails

👉 Use CSV if possible

---

## ❌ Empty Query Results

- Upload file first
- Ensure FAISS index loaded

---

# 🚀 Future Improvements

- Multi-file query support
- UI dashboard (React)
- Authentication system
- Cloud deployment
- Advanced analytics engine

---

# 🧠 Author

Built as an AI/ML + Backend portfolio project demonstrating:

- Hybrid AI systems
- RAG pipelines
- LLM integration
- Vector databases
- Scalable backend design

---

## 👨‍💻 About the Project

```
This project demonstrates a hybrid AI architecture combining deterministic data processing with retrieval-augmented generation (RAG) to ensure both accuracy and flexibility in financial query handling.
```

## Markdown

```
- Combines structured computation with LLM reasoning
- Avoids hallucination in financial calculations
- Balances accuracy (DataFrame) with flexibility (RAG)
```
## docs
<img width="1850" height="1053" alt="image" src="https://github.com/user-attachments/assets/6caa1884-efd3-42d8-a75d-99526f092d6b" />

## rag output
<img width="1850" height="1053" alt="image" src="https://github.com/user-attachments/assets/9f05cf47-0e95-44aa-afad-fdf2cd9cba73" />
<img width="1850" height="1053" alt="image" src="https://github.com/user-attachments/assets/726de8a2-e8ff-48e9-a521-ab03f85af95c" />

## upload
<img width="1850" height="1053" alt="image" src="https://github.com/user-attachments/assets/d95e3fe9-5bb5-4768-9bea-015d1bc08606" />

## dataframe output
<img width="1850" height="1053" alt="image" src="https://github.com/user-attachments/assets/ebbd2eff-7f87-44ce-b138-a7907ad1b882" />


---
