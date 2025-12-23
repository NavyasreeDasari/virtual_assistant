import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Document Assistant", layout="centered")
st.title("📄 AI Document Assistant")

# -----------------------------
# Load & prepare documents (run once)
# -----------------------------
@st.cache_resource
def setup_vector_store():
    loader = TextLoader("data/sample.txt")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store

vector_store = setup_vector_store()

# -----------------------------
# Chat model
# -----------------------------
llm = ChatOllama(model="phi", temperature=0.3)

# -----------------------------
# Chat input
# -----------------------------
query = st.text_input("Ask a question about the document:")

if query:
    # Retrieve relevant chunks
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
