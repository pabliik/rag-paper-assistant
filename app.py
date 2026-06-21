import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()
KEY = os.getenv("GEMINI_API_KEY")

# Load the index + model ONCE and cache them. Without this decorator,
# Streamlit would reload everything on every keystroke/click.
@st.cache_resource
def load_pipeline():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        "faiss_index", embeddings, allow_dangerous_deserialization=True
    )
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=KEY)
    return vectorstore, llm

vectorstore, llm = load_pipeline()

# --- The grounded answer function (same logic as your script) ---
def answer_question(question, k=5, threshold=1.3):
    # Retrieve WITH scores this time
    results_with_scores = vectorstore.similarity_search_with_score(question, k=k)

    # The best (lowest) score is the first result. If even that is too far, refuse early.
    best_score = results_with_scores[0][1]
    if best_score > threshold:
        return "No relevant content found in the documents.", [], best_score

    # Otherwise proceed as before — strip the scores off, keep the chunks
    results = [doc for doc, score in results_with_scores]
    context = "\n\n".join(
        f"[page {c.metadata['page_label']}]: {c.page_content}" for c in results
    )
    prompt = f"""You are a research assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the provided context."
Cite the page number(s) you used.

Context:
{context}

Question: {question}

Answer:"""
    answer = llm.invoke(prompt)
    return answer.content, results, best_score

# --- The UI ---
st.title("RAG Paper Assistant")
st.caption("Ask questions about 'Attention Is All You Need'")

question = st.text_input("Your question:")

if question:
    with st.spinner("Searching and answering..."):
        answer, sources, best_score = answer_question(question)

    st.subheader("Answer")
    st.write(answer)
    st.caption(f"Best match distance: {best_score:.2f}")  # shows the score — nice for a demo

    if sources:  # only show panel when we actually used sources
        st.subheader("Retrieved sources")
        for i, chunk in enumerate(sources):
            with st.expander(f"Source {i+1} — page {chunk.metadata['page_label']}"):
                st.write(chunk.page_content)