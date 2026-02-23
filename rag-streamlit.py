import os
import streamlit as st
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables


OPEN_AI_ENDPOINT = st.secrets["OPEN_AI_ENDPOINT"]
OPEN_AI_KEY = st.secrets["OPEN_AI_KEY"]
CHAT_MODEL = st.secrets["CHAT_MODEL"]
EMBEDDING_MODEL = st.secrets["EMBEDDING_MODEL"]
SEARCH_URL = st.secrets["SEARCH_ENDPOINT"]
SEARCH_KEY = st.secrets["SEARCH_KEY"]
INDEX_NAME = st.secrets["INDEX_NAME"]

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_version="2024-12-01-preview",
    azure_endpoint=OPEN_AI_ENDPOINT,
    api_key=OPEN_AI_KEY
)

# Streamlit UI
st.set_page_config(page_title="Margie's Travel Assistant", layout="wide")
st.title("✈️ Margie's Travel Assistant")
st.write("Ask anything about travel services offered by Margie's Travel.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a travel assistant that provides information on travel services available from Margie's Travel."}
    ]

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

# User input
user_input = st.chat_input("Type your question here...")

if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    # RAG parameters
    rag_params = {
        "data_sources": [
            {
                "type": "azure_search",
                "parameters": {
                    "endpoint": SEARCH_URL,
                    "index_name": INDEX_NAME,
                    "authentication": {
                        "type": "api_key",
                        "key": SEARCH_KEY,
                    },
                    "query_type": "vector",
                    "embedding_dependency": {
                        "type": "deployment_name",
                        "deployment_name": EMBEDDING_MODEL,
                    },
                }
            }
        ]
    }

    # Call Azure OpenAI
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=st.session_state.messages,
        extra_body=rag_params
    )

    assistant_reply = response.choices[0].message.content

    # Display assistant response
    with st.chat_message("assistant"):
        st.write(assistant_reply)

    # Save to history
    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})