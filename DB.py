from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
load_dotenv()

## LOAD DATA USNG PYPDFLOADER

data = PyPDFLoader("document loaders/genai-principles.pdf")
docs = data.load()

## HUGE DATA SO SPLIT THE DATA INTO CHUNKS USING RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter( chunk_size = 1000, chunk_overlap = 100)
chunks = splitter.split_documents(docs)

## CHOOSE AN EMBEDDING MODEL TO CREATE THE EMBEDDINGS OF THE CHUNKS

embedding_model = HuggingFaceEmbeddings()

## PERFORM EMNEDDING AND PUT IT IN VECTOR_STORE 

vector_store = Chroma.from_documents( documents = chunks, embedding = embedding_model ,persist_directory="Chroma-DB" )

## PERFORM SIMILARITY SEARCH 

result = vector_store.similarity_search("what are Generative artificial intelligence ",k=2)

## PRINT THE RESULT IN A FOR LOOP

for r in result:
    print(r.page_content)






