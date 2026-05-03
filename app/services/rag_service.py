"""
RAG SERVICE LAYER

This module handles:
1. Converting data into embeddings
2. Storing embeddings in FAISS (vector DB)
3. Retrieving relevant context using similarity search
4. Generating answers using LLM (via Ollama)

Flow:
Upload File → Extract Data → Chunk → Embed → Store (FAISS)
User Query → Embed Query → Retrieve → Send to LLM → Answer
"""

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama
import json
import os
import re

dataframe_store = None

# 🔹 Load embedding model
# Converts text → vector (semantic meaning)
model = SentenceTransformer("all-MiniLM-L6-v2")

# 🔹 FAISS setup (vector database)
# L2 distance = similarity metric
dimension = 384
index = faiss.IndexFlatL2(dimension)

# 🔹 Stores original text chunks (mapped to embeddings)
documents = []

def chunk_text(df):
  """
  Convert structured data (DataFrame) into text chunks.

  Each row becomes a single chunk:
  Example:
  "date: 2026-04-01 | amount: 450 | category: Food"

  Why?
  - Keeps transactions atomic
  - Improves retrieval accuracy
  """
  chunks = []

  for _, row in df.iterrows():
    chunk = " | ".join(
      f"{col}: {val}"
      for col, val in row.items()
    )
    chunks.append(chunk)

  return chunks

def add_to_index(data):
  """
  Add data to FAISS index.

  Handles:
  - CSV (DataFrame) → row-based chunks
  - PDF/Text → fixed-size chunks

  Steps:
  1. Chunk data
  2. Remove duplicates
  3. Convert to embeddings
  4. Store in FAISS
  """
  global dataframe_store
  
  if isinstance(data, str):
    # For unstructured text (PDF)
    chunks = [data[i:i+300] for i in range(0, len(data), 300)]
  else:
    dataframe_store = data
    chunks = chunk_text(data) # For structured data (CSV)

  # 🔹 Remove duplicate chunks (important for accuracy)
  chunks = list(set(chunks))

  # 🔹 Convert text → embeddings
  embeddings = model.encode(chunks)

  # 🔹 Store embeddings in FAISS
  index.add(np.array(embeddings).astype("float32"))

  # 🔹 Store raw text for retrieval
  documents.extend(chunks)

  return len(chunks)

def save_index():
  """
  Persist FAISS index and documents to disk.

  Why?
  - Avoid recomputing embeddings
  - Keep data across server restarts
  """
  os.makedirs("storage", exist_ok=True)

  # Save FAISS index
  faiss.write_index(index, "storage/faiss_index.bin")

  # Save documents safely
  with open("storage/documents.json", "w", encoding="utf-8") as f:
    json.dump(documents, f)

def load_index():
  """
  Load FAISS index + documents from disk.

  Includes safety check to ensure:
  index size == document count
  """
  global index, documents

  if os.path.exists("storage/faiss_index.bin"):
    index = faiss.read_index("storage/faiss_index.bin")

  if os.path.exists("storage/documents.json"):
    with open("storage/documents.json", "r", encoding="utf-8") as f:
      documents = json.load(f)

  # Safety check (prevents crashes / mismatch bugs)
  if index.ntotal != len(documents):
    print("Mismatch detected. Resetting index.")
    index.reset()
    documents.clear()

def query_index(query, top_k=3):
  """
  Retrieve top-k relevant chunks using semantic search.

  Steps:
  1. Convert query → embedding
  2. Search FAISS index
  3. Return closest matches

  Output:
  [
    { text: "...", distance: 0.9 }
  ]
  """
  if len(documents) == 0:
      return []

  # Convert query → embedding
  query_embedding = model.encode([query])

  # Search in FAISS
  distances, indices = index.search(np.array(query_embedding), top_k)

  results = []

  for i, idx in enumerate(indices[0]):
    if idx == -1:
      continue

    # Ensure index is valid
    if idx <= len(documents) - 1:
      results.append({
        "text": documents[idx],
        "distance": float(distances[0][i])
      })

  return results

def generate_answer(query, retrieved_chunks):
  """
  Generate final answer using LLM.

  Steps:
  1. Combine retrieved chunks → context
  2. Send prompt to LLM (Ollama)
  3. Return generated answer

  Note:
  - LLM is used for reasoning, not storage
  - Accuracy depends on retrieved context
  """
  context = "\n\n".join([item["text"] for item in retrieved_chunks])

  prompt = f"""
  You are a financial data analyst.

  STRICT RULES:
  - Use ONLY the provided context
  - Do NOT make assumptions
  - If data is missing, say: "I don't have enough data"
  - Always include numbers in your answer

  CONTEXT:
  {context}

  QUESTION:
  {query}

  INSTRUCTIONS:
  - Analyze the transactions carefully
  - Perform calculations if needed
  - Give a clear and concise answer

  FINAL ANSWER:
  """

  response = ollama.chat(
    model="phi3:mini",
    messages=[{"role": "user", "content": prompt}]
  )

  return response["message"]["content"]

# ==============================
# 🧠 SMART QUERY (DATAFRAME ENGINE)
# ==============================

def plan_query(query):
  global dataframe_store

  if dataframe_store is None:
      return None

  schema = {
      "columns": dataframe_store.columns.tolist(),
      "sample": dataframe_store.head(3).to_dict(orient="records")
  }

  prompt = f"""
  You are a data analyst.

  Return ONLY valid JSON.
  No explanation.
  No text.
  No markdown.

  Format:
  {{
    "intent": "sum | avg | max | list",
    "target_column": "column name",
    "filters": {{
      "column": "value"
    }}
  }}

  Schema:
  {schema}

  Query:
  {query}
  """
  response = ollama.chat(
      model="phi3:mini",
      messages=[{"role": "user", "content": prompt}]
  )

  raw_output = response["message"]["content"]
  print("RAW LLM OUTPUT:\n", raw_output)
  plan = extract_json(raw_output)
  print("PARSED PLAN:", plan)
  return plan

def execute_plan(plan):
  global dataframe_store

  if not plan or dataframe_store is None:
      return None

  df = dataframe_store.copy()

  intent = plan.get("intent")
  col = plan.get("target_column")
  filters = plan.get("filters", {})

  # Apply filters
  for f_col, f_val in filters.items():
      if f_col in df.columns:
          df = df[df[f_col].astype(str).str.lower() == str(f_val).lower()]

  if df.empty:
    return "No matching data found"

  if col not in df.columns:
    return None

  if intent == "sum":
    return f"Total {col} is {df[col].sum()}"

  if intent == "avg":
    return f"Average {col} is {df[col].mean():.2f}"

  if intent == "max":
    row = df.loc[df[col].idxmax()]
    return f"Max {col} is {row[col]}"

  if intent == "list":
    return df.head().to_dict(orient="records")

  return None

def extract_json(text):
  try:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
      return json.loads(match.group())
  except Exception as e:
    print("JSON parse error:", e)

  return None
  
def smart_query(query):
  plan = plan_query(query)
  print("PLAN:", plan)   # 👈 add this
  return execute_plan(plan)