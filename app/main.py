from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS

# -----------------------------
# 1. Load and prepare documents
# -----------------------------
loader = TextLoader("data/sample.txt")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)

# -----------------------------
# 2. Create embeddings & vector store
# -----------------------------
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = FAISS.from_documents(chunks, embeddings)

# -----------------------------
# 3. Create chat model
# -----------------------------
llm = ChatOllama(
    model="phi",
    temperature=0.3
)


# -----------------------------
# 4. Ask a question
# -----------------------------
query = "What is a virtual assistant and what can it do?"

# Retrieve relevant chunks
retrieved_docs = vector_store.similarity_search(query, k=2)

# Combine retrieved text
context = "\n\n".join([doc.page_content for doc in retrieved_docs])

# -----------------------------
# 5. Create prompt
# -----------------------------
prompt = f"""
You are a helpful assistant.
Answer the question ONLY using the information provided below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}
"""

# -----------------------------
# 6. Generate answer
# -----------------------------
response = llm.invoke(prompt)

print("\nQuestion:")
print(query)

print("\nAnswer:")
print(response.content)
