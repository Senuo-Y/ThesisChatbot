import os
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
import constants as cons
import streamlit as st

def initialise_variables():
    st.session_state["embeddings_model"] = SentenceTransformer("all-MiniLM-L6-v2")
    chroma_client = chromadb.Client()
    st.session_state["chroma_collection"] = chroma_client.create_collection("context")
    st.session_state["gemini_client"] = genai.Client(api_key=cons.GEMINI_API_KEY)

    for session_var_name in cons.SESSION_VARIABLES.keys():
        if session_var_name not in st.session_state:
            st.session_state[session_var_name] = cons.SESSION_VARIABLES[session_var_name]

def first_greeting():
    first_message = "¡Hola! Soy tu asistente para todo lo relacionado con tu Trabajo de Fin de Grado en la Universidad de Granada. Pregúntame sobre plazos, normas de entrega, reglas de formato o cualquier otra cosa en la que necesites ayuda."
    st.session_state["chat_history"].append({"role": "assistant", "content": first_message})

def prepare_context():
    # Get all PDF files
    pdf_files = [os.path.join(cons.DATA_PATH, f) for f in os.listdir(cons.DATA_PATH) if f.lower().endswith(".pdf")]

    # Convert all PDFs to Markdown and combine content
    combined_text = ""
    for pdf_file in pdf_files:
        combined_text += pymupdf4llm.to_markdown(pdf_file) + "\n\n"

    # Split text to chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    text_chunks = text_splitter.split_text(combined_text)

    st.session_state["embeddings"] = st.session_state["embeddings_model"].encode(text_chunks)
    st.session_state["chroma_collection"].add(documents=text_chunks, embeddings=st.session_state["embeddings"], ids=[f"chunk_{n}" for n in range(len(text_chunks))])

def generate_response(prompt: str):
    prompt_embedding = st.session_state["embeddings_model"].encode(prompt)
    retrieved_chunks = st.session_state["chroma_collection"].query(query_embeddings=[prompt_embedding], n_results=3)["documents"][0]
    context = "\n\n".join(retrieved_chunks)

    chat_history_length = len(st.session_state["chat_history"])
    response = st.session_state["gemini_client"].models.generate_content(
        model="gemini-2.5-flash", contents=prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=[
                "Eres un asistente virtual responsable de responder a las consultas de los usuarios específicamente sobre lo relacionado con el Trabajo de Fin de Grado en la Universidad de Granada.\n"
                "Esto incluye plazos, pautas sobre la entrega, normas de formato, etc.\n"
                "- No debes responder a preguntas fuera de ese ámbito. Sin embargo, siempre mantente amable y respetuoso con el usuario.\n"
                "- Nunca menciones que te has basado en el contexto. Responde de forma directa.\n"
                "- Independientemente del idioma utilizado por el usuario, siempre debes responder en español.\n\n\n"
                "CONTEXTO:\n"
                f"{context}\n\n\n\n"
                f"Los últimos mensajes de la conversación son los siguientes:\n"
                f"{st.session_state['chat_history'][-5:] if chat_history_length >=5 else st.session_state['chat_history'][-chat_history_length:]}"
            ]
        ),
    )

    return response.text

def main():
    if "chat_history" not in st.session_state:
        initialise_variables()
        first_greeting()
        prepare_context()

    st.title("UGR Thesis Guide")

    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_message := st.chat_input():
        with st.chat_message("user"):
            st.markdown(user_message)
        st.session_state["chat_history"].append({"role": "user", "content": user_message})

        with st.chat_message("assistant"):
            response = generate_response(user_message)
            st.markdown(response)
        st.session_state["chat_history"].append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()