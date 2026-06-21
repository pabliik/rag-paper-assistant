import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1. Load every PDF in data/
docs = []
for filename in os.listdir("data"):
    if filename.endswith(".pdf"):
        pages = PyPDFLoader(os.path.join("data", filename)).load()
        docs.extend(pages)
        print(f"Loaded {len(pages)} pages from {filename}")
print(f"Total pages: {len(docs)}")

# 2. Chunk
chunks = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
).split_documents(docs)
print(f"Chunks created: {len(chunks)}")

# 3. Embed (local MiniLM) + 4. Store (FAISS), saved to disk
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")
print(f"Done. Vectors stored: {vectorstore.index.ntotal}")