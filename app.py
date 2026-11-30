import os
import tempfile
 
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
 
load_dotenv()
 
PERSIST_DIR = "Chroma-DB"
 
# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="Ask your PDF", page_icon="📄", layout="centered")
 
st.markdown(
    """
    <style>
    .block-container { max-width: 760px; padding-top: 2.5rem; }
    h1 { font-weight: 650; letter-spacing: -0.02em; }
    .doc-pill {
        display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px;
        background: rgba(120,120,120,0.12); font-size: 0.85rem; margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
 
 
# ------------------------------------------------- cached models (load once)
@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedding_model():
    return HuggingFaceEmbeddings()
 
 
@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatGroq(model_name="openai/gpt-oss-120b")
 
 
# Same prompt as main.py
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """you are a helpful ai assistant answer the follwing question briefly and if you couldnt find the answer simply say i dont know the answer to it """,
        ),
        (
            "human",
            """context : {context}
             question : {question}""",
        ),
    ]
)
 
 
# ------------------------------------------------------ DB.py pipeline
def index_pdf(uploaded_file):
    """Same steps as DB.py: load -> split -> embed -> store in Chroma."""
    embedding_model = get_embedding_model()
 
    # PyPDFLoader needs a file path, so write the upload to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
 
    try:
        data = PyPDFLoader(tmp_path)
        docs = data.load()
    finally:
        os.remove(tmp_path)
 
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
 
    # Clear any previously uploaded PDF so answers only come from the new one
    try:
        Chroma(
            persist_directory=PERSIST_DIR, embedding_function=embedding_model
        ).delete_collection()
    except Exception:
        pass
 
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=PERSIST_DIR,
    )
    return vector_store, len(docs), len(chunks)
 
 
# ------------------------------------------------------ main.py pipeline
def answer_question(vector_store, query):
    """Same steps as main.py: MMR retrieve -> build context -> LLM."""
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5},
    )
    docs = retriever.invoke(query)
    context = "".join([i.page_content for i in docs])
    final_prompt = prompt.invoke({"context": context, "question": query})
    response = get_llm().invoke(final_prompt)
    return response.content
 
 
# ------------------------------------------------------------ session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "file_key" not in st.session_state:
    st.session_state.file_key = None
if "doc_info" not in st.session_state:
    st.session_state.doc_info = None
 
# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Your document")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
 
    if uploaded is not None:
        file_key = f"{uploaded.name}-{uploaded.size}"
        if file_key != st.session_state.file_key:
            with st.spinner("Reading and indexing your PDF…"):
                try:
                    store, n_pages, n_chunks = index_pdf(uploaded)
                    st.session_state.vector_store = store
                    st.session_state.file_key = file_key
                    st.session_state.doc_info = (uploaded.name, n_pages, n_chunks)
                    st.session_state.messages = []  # new document, new chat
                except Exception as e:
                    st.error(f"Couldn't process this PDF: {e}")
 
    if st.session_state.doc_info:
        name, n_pages, n_chunks = st.session_state.doc_info
        st.success(f"Ready: {name}")
        st.caption(f"{n_pages} pages · {n_chunks} chunks indexed")
 
    if st.session_state.messages:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
 
# --------------------------------------------------------------------- body
st.title("Ask your PDF")
 
if st.session_state.vector_store is None:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()
 
st.markdown(
    f'<span class="doc-pill">{st.session_state.doc_info[0]}</span>',
    unsafe_allow_html=True,
)
 
# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
 
# Chat input
query = st.chat_input("Ask a question about your PDF")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
 
    with st.chat_message("assistant"):
        with st.spinner("Searching the document…"):
            try:
                reply = answer_question(st.session_state.vector_store, query)
            except Exception as e:
                reply = f"Something went wrong while answering: {e}"
        st.markdown(reply)
 
    st.session_state.messages.append({"role": "assistant", "content": reply})