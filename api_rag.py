import streamlit as st
import langdetect
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

st.title("💳 Razorpay API Documentation Assistant (RAG)")

# -----------------------------------
# 1️⃣ Sample Razorpay API Documentation
# (Replace this later with full docs or PDF)
# -----------------------------------
RAZORPAY_DOCS = """
Razorpay Order Creation API:

Endpoint:
POST https://api.razorpay.com/v1/orders

Headers:
Authorization: Basic YOUR_API_KEY:YOUR_SECRET

Body Parameters:
- amount (integer): Amount in smallest currency unit (e.g., paise)
- currency (string): Currency code (e.g., INR)
- receipt (string): Order receipt ID

Example Request:
{
  "amount": 50000,
  "currency": "INR",
  "receipt": "receipt#1"
}

Payment Capture API:

Endpoint:
POST https://api.razorpay.com/v1/payments/{payment_id}/capture

Body Parameters:
- amount (integer): Amount to capture in paise
- currency (string): INR

Webhook Verification:
Razorpay sends a signature in header 'X-Razorpay-Signature'.
Use your webhook secret to verify using HMAC SHA256.
"""

# -----------------------------------
# 2️⃣ Cache Model & Vector DB
# -----------------------------------
@st.cache_resource
def load_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

@st.cache_resource
def load_vectorstore():
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(RAZORPAY_DOCS)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    return FAISS.from_texts(chunks, embeddings)

tokenizer, model = load_model()
vectorstore = load_vectorstore()

# -----------------------------------
# 3️⃣ Generate Answer Function
# -----------------------------------
def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=200
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------------------
# 4️⃣ User Input
# -----------------------------------
query = st.text_input("Ask a question about Razorpay API")

if query:
    try:
        lang = langdetect.detect(query)
        st.write(f"Detected language: {lang}")
    except:
        st.write("Language detection failed")

    # Retrieve relevant documentation
    results = vectorstore.similarity_search(query, k=3)
    context = "\n".join([r.page_content for r in results])

    # Better GPT-style instruction
    prompt = f"""
You are a helpful API documentation assistant for Razorpay.
Answer clearly and professionally.
If the answer is not found in the context, say you do not know.

Context:
{context}

User Question:
{query}

Answer:
"""

    answer = generate_answer(prompt)

    st.subheader("📘 Answer")
    st.write(answer)