from langchain_community.document_loaders import PyPDFLoader  #used to load and read the plain text
from langchain_text_splitters import RecursiveCharacterTextSplitter # used to split the plain text into chunks
from langchain_google_genai import GoogleGenerativeAIEmbeddings # to create embeddings
from langchain_community.vectorstores import Chroma # it is a database used to store the vectors of chunks
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import tempfile  # it is used to create a path as same as in os to work with pypdfloader
import os

# Load environment variables
load_dotenv()

st.title("Chat with your PDF")
user_input = st.chat_input("Enter your queries")
uploaded_file = st.file_uploader("Upload your PDF", type='pdf')

# Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

if uploaded_file is not None:
    st.success(f'{uploaded_file.name} uploaded successfully')

    # Handle new file upload
    if "current_file" not in st.session_state or st.session_state["current_file"] != uploaded_file.name:
        st.session_state["current_file"] = uploaded_file.name
        st.session_state["messages"] = [] #refreshing the chat view
        if "vectorstore" in st.session_state:
            st.session_state["vectorstore"].delete_collection()  #clearing the old data of chroma
            st.session_state.pop("vectorstore", None) # setting vectorstore to none

    # Process PDF only once
    if "vectorstore" not in st.session_state:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path) #creating object
        pages = loader.load() #loading pdf

        #splitting into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200 # overlaps the characters with next chunk
        )
        chunks = splitter.split_documents(pages)

        #converting chunks into vectors and store in ChromaDB
        st.session_state["vectorstore"] = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

    # Initialize messages
    if "messages" not in st.session_state:
        st.session_state["messages"] = [] #creating chat list

    # Display chat history
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Handle user input
    if user_input:
        results = st.session_state["vectorstore"].similarity_search(user_input, k=3)
        context = "\n\n".join([result.page_content for result in results])

        client = Groq(api_key=os.getenv("GROQ_API_KEY"))  # api calling
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": """You are a helpful and friendly document assistant. 
                You help users understand and explore the content of their uploaded document.

                Guidelines:
                - Answer ONLY from the provided context
                - Respond in a natural, conversational and human friendly tone
                - Keep answers clear and concise unless asked to elaborate
                - If the answer is not found in the context, politely say:
                'I can only answer questions related to the uploaded document. 
                It seems your question is outside the scope of this document. 
                Feel free to ask anything related to it!'
                - Never make up information outside the context
                - If user greets you, respond warmly and tell them what document you can help with
                """}, #setting system instructions
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {user_input}"}
            ]
        )

        answer = response.choices[0].message.content

        st.session_state["messages"].append({"role": "user", "content": user_input})
        st.session_state["messages"].append({"role": "assistant", "content": answer})
        st.rerun()

else:
    st.info("Please upload a file to get started")