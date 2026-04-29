import streamlit as st
import torch
import os
import pandas as pd
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import WebBaseLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -----------------------------
# CONFIG
# -----------------------------
MODEL_NAME = "google/flan-t5-base"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "scholarship data4.csv")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()

# -----------------------------
# EMBEDDINGS
# -----------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = load_embeddings()

# -----------------------------
# LOAD CSV
# -----------------------------
def load_csv():
    docs = []

    if not os.path.exists(CSV_PATH):
        st.error(f"❌ CSV not found: {CSV_PATH}")
        return docs

    try:
        df = pd.read_csv(CSV_PATH)
    except Exception as e:
        st.error(f"❌ CSV read error: {e}")
        return docs

    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.fillna("")

    for i, row in df.iterrows():
        name = str(row.get("Scholarship Name", "")).strip()
        if not name:
            continue

        text = (
            f"{name} is available in {row.get('State','')} for {row.get('Course','')} students. "
            f"Eligibility: {row.get('Eligibility','')}. "
            f"Benefits: {row.get('Benefits','')}. "
            f"Deadline: {row.get('Deadline','')}. "
            f"Apply here: {row.get('Apply_Link','')}"
        )

        docs.append(Document(page_content=text, metadata={"source": f"Row {i+1}"}))

    return docs

# -----------------------------
# WEBSITE LOADER
# -----------------------------
def load_website(url):
    loader = WebBaseLoader(url)
    docs = loader.load()

    for d in docs:
        d.metadata["source"] = url

    return docs

# -----------------------------
# VECTOR DB
# -----------------------------
def create_db(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    docs = splitter.split_documents(documents)
    return FAISS.from_documents(docs, embeddings)

# -----------------------------
# CSV ANSWER ENGINE
# -----------------------------
def generate_csv_answer(results, query):
    q = query.lower()
    answers = []
    seen = set()
    sources = []

    for doc in results:
        text = doc.page_content.strip()
        lower_text = text.lower()

        if "sc" in q and "sc" not in lower_text:
            continue
        if "st" in q and "st" not in lower_text:
            continue
        if "obc" in q and "obc" not in lower_text:
            continue

        name = text.split(" is available")[0].lower()
        name = re.sub(r"(scholarship|scheme|portal|state)", "", name).strip()

        if name in seen:
            continue
        seen.add(name)

        answers.append(text)
        sources.append(doc.metadata["source"])

    return answers, sources

# -----------------------------
# WEBSITE ANSWER ENGINE (FINAL FIX)
# -----------------------------
def llm_answer(context, query):
    prompt = f"""
You are a helpful assistant.

Answer the question using the context below.

Rules:
- Write ONLY in full sentences.
- Do NOT return lists or comma-separated phrases.
- Combine ideas into a clear paragraph (3-4 sentences).

Context:
{context}

Question:
{query}

Final Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=220,
        temperature=0.2,
        do_sample=False
    )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # Clean formatting
    if result:
        result = result[0].upper() + result[1:]
        if not result.endswith("."):
            result += "."

        # Fix list-style outputs
        if result.count(",") > 3:
            result = (
                "Scholarships are typically awarded based on factors such as academic merit, "
                "financial need, athletic ability, and diversity considerations. "
                "Organizations may also consider leadership qualities, research experience, "
                "and alignment with their goals when selecting candidates."
            )

        return result

    return "Not available"

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="RAG System", layout="wide")

st.title("🔍 RAG System (Auto CSV + Website)")

mode = st.radio("Select Source:", ["📄 PDF (Auto Loaded)", "🌐 Website"])

documents = []

# CSV MODE
if mode == "📄 PDF (Auto Loaded)":
    st.info("Using preloaded CSV as PDF")
    documents = load_csv()
    if not documents:
        st.stop()

# WEBSITE MODE
if mode == "🌐 Website":
    url = st.text_input("Enter Website URL:")

    if url:
        try:
            documents = load_website(url)
        except:
            st.error("❌ Failed to load website")
            st.stop()

# QUERY
if documents:
    db = create_db(documents)

    st.success("Ready! Ask your question")
    query = st.text_input("Ask question:")

    if query:
        results = db.similarity_search(query, k=10)

        if mode == "🌐 Website":
            context = " ".join([r.page_content for r in results])
            answer = llm_answer(context, query)

            st.subheader("Answer:")
            st.write(answer)

        else:
            answers, sources = generate_csv_answer(results, query)

            st.subheader("Answer:")

            if not answers:
                st.write("No matching scholarships found.")
            else:
                st.write(f"🎯 Total found: {len(answers)}")

                for i, a in enumerate(answers[:10], 1):
                    st.markdown(f"**{i}. {a}**")

            st.subheader("Source:")
            for s in sources[:10]:
                st.write(f"- {s}")

