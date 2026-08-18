import streamlit as st
import os

from dotenv import load_dotenv
from PyPDF2 import PdfReader
from groq import Groq

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


load_dotenv()

st.set_page_config(
    page_title="PDF Q&A RAG",
    page_icon="📚"
)

st.title("📚 PDF Question Answering - RAG")
st.write("Upload a PDF and ask questions about it.")


pdf_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if pdf_file:

    # -----------------------------
    # 1. READ PDF
    # -----------------------------
    reader = PdfReader(pdf_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"


    # -----------------------------
    # 2. SPLIT TEXT INTO CHUNKS
    # -----------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    st.success(f"PDF loaded! Created {len(chunks)} text chunks.")


    # -----------------------------
    # 3. CREATE EMBEDDINGS
    # -----------------------------
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    # -----------------------------
    # 4. STORE IN CHROMADB
    # -----------------------------
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings
    )


    # -----------------------------
    # 5. USER QUESTION
    # -----------------------------
    question = st.text_input(
        "Ask a question about the PDF:"
    )


    if question:

        # -----------------------------
        # 6. RETRIEVE RELEVANT CHUNKS
        # -----------------------------
        relevant_chunks = vectorstore.similarity_search(
            question,
            k=3
        )

        context = "\n\n".join(
            [doc.page_content for doc in relevant_chunks]
        )


        # -----------------------------
        # 7. SEND CONTEXT TO GROQ
        # -----------------------------
        client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )


        prompt = f"""
You are a helpful document assistant.

Answer the question using ONLY the information
provided in the document context.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

If the answer is not present in the document,
say:

"I could not find the answer in the document."
"""


        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )


        answer = response.choices[0].message.content


        # -----------------------------
        # 8. DISPLAY ANSWER
        # -----------------------------
        st.subheader("🤖 Answer")

        st.write(answer)