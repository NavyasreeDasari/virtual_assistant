import streamlit as st
import os
import tempfile

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Document Assistant", layout="centered")
st.title("📄 AI Document Assistant")

# -----------------------------
# File upload
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload TXT or PDF documents",
    type=["txt", "pdf"],
    accept_multiple_files=True
)

# -----------------------------
# Setup vector store from uploads
# -----------------------------
@st.cache_resource
def build_vector_store(uploaded_files):
    all_documents = []

    for uploaded_file in uploaded_files:
        suffix = uploaded_file.name.split(".")[-1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        if uploaded_file.name.endswith(".txt"):
            loader = TextLoader(tmp_path)
            all_documents.extend(loader.load())

        elif uploaded_file.name.endswith(".pdf"):
            loader = PyPDFLoader(tmp_path)
            all_documents.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(all_documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store

# -----------------------------
# Initialize vector store
# -----------------------------
if uploaded_files:
    vector_store = build_vector_store(uploaded_files)
    st.success("Documents processed successfully!")

    # Chat model
    llm = ChatOllama(model="phi", temperature=0.3)

    # User question
    query = st.text_input("Ask a question about the uploaded documents:")

    if query:
        docs = vector_store.similarity_search(query, k=2)
        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
        You are a helpful assistant.
        Answer ONLY using the context below.
        If the answer is not in the context, say "I don't know".

        Context:
        {context}

        Question:
        {query}
        """

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)

else:
    st.info("Please upload at least one document to begin.")
