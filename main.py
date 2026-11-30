from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = HuggingFaceEmbeddings()

vector_store = Chroma(
    persist_directory="Chroma-DB",
    embedding_function= embedding_model
)

retriever = vector_store.as_retriever(
    search_type = 'mmr',
    search_kwargs = {"k":3,
                     "fetch_k":10,
                     "lambda_mult":0.5}
)


llm = ChatGroq(model_name = "openai/gpt-oss-120b")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system",'''you are a helpful ai assistant answer the follwing question briefly and if you couldnt find the answer simply say i dont know the answer to it '''
         ),
         (
             "human", '''context : {context}
             question : {question}'''
         )
    ]

)

print("RAG SYSTEM CREATED")

print("0 to exit")

while True :
    query = input("YOU : ")
    if query == "0":
          break
    docs = retriever.invoke(query)

    context = "".join([i.page_content for i in docs])

    final_prompt = prompt.invoke({"context": context,
                                   "question": query})
     
    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")

