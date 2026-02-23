import streamlit as st
import langdetect
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

st.title("Multilingual Policy Q&A - RAG Demo")

# ----------------------------
# Cache heavy models
# ----------------------------
@st.cache_resource
def load_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

@st.cache_resource
def load_vectorstore():
    raw_text = """The government provides free healthcare for all citizens.
    This policy covers primary care, emergency services, and essential medicines."""

    splitter = CharacterTextSplitter(chunk_size=200)
    chunks = splitter.split_text(raw_text)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    return FAISS.from_texts(chunks, embeddings)

tokenizer, model = load_model()
vectorstore = load_vectorstore()

def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=150)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ----------------------------
# User Input
# ----------------------------
query = st.text_input("Ask your question")

if query:
    try:
        lang = langdetect.detect(query)
    except:
        lang = "en"
        st.write("Language detection failed")
    # 🔥 Language instruction
    if lang == "hi":
        language_instruction = "Answer in Hindi."
    else:
        language_instruction = "Answer in the same language as the question."



    results = vectorstore.similarity_search(query, k=2)
    context = "\n".join([r.page_content for r in results])

    prompt = f"""
    You are a helpful assistant.
    {language_instruction}

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    answer = generate_answer(prompt)
    st.subheader("Answer")
    st.write(answer)
    try:
        lang = langdetect.detect(query)
        st.write(f"Detected Language: {lang}")
    except:
        st.write("Language detection failed")

    results = vectorstore.similarity_search(query, k=2)
    context = "\n".join([r.page_content for r in results])

    prompt = f"""
    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    answer = generate_answer(prompt)
    st.subheader("Answer")
    st.write(answer)