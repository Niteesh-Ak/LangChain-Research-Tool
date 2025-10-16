import os
import streamlit as st
from dotenv import load_dotenv
from modules.document_loader import load_documents
from modules.text_splitter import split_documents
from modules.vector_store import create_vector_store, load_vector_store
from modules.chat_chain import build_chat_chain

# Load environment variables
load_dotenv()

st.set_page_config(page_title="Smart Document Summarizer + Chat", layout="wide")

st.title("🤖 Smart Document Summarizer + Chat (Groq-powered)")
st.write("Upload one or more documents, then ask anything about them!")

uploaded_files = st.file_uploader(
    "Upload PDFs, DOCX, or TXT files",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True
)

vectorstore = None
chat_chain = None

# If user uploaded files
if uploaded_files:
    with st.spinner("📚 Processing documents..."):
        docs = load_documents(uploaded_files)
        splitted_docs = split_documents(docs)
        vectorstore = create_vector_store(splitted_docs)  # embed once
        chat_chain = build_chat_chain(vectorstore)
        st.success("✅ Documents indexed successfully!")

# If no new upload, try loading existing embeddings
elif os.path.exists("vectorstore"):
    with st.spinner("📂 Loading existing embeddings..."):
        vectorstore = load_vector_store()
        chat_chain = build_chat_chain(vectorstore)
        st.success("✅ Existing embeddings loaded successfully!")

# Ask questions if chat chain is ready
if chat_chain:
    user_input = st.text_input("💬 Ask something about your documents:")
    if user_input:
        with st.spinner("🧠 Thinking..."):
            response = chat_chain.invoke({"query": user_input})
            st.write("### 🗣️ Response:")
            st.write(response["result"])
else:
    st.info("Please upload at least one document to begin.")
