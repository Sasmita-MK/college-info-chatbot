import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import streamlit as st
import os
from auth import login_user
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Fetch API key
api_key = "AIzaSyCk0e-c1mw1ZYIFfViOjZGBA4UZb-EMjZE"

# Check if API key is loaded
if not api_key:
    st.error("❌ GOOGLE_API_KEY not found. Please add it to your .env file.")
    st.stop()  # Stop execution if API key is missing"

# Initialize LLM with try-except
try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0,
        streaming=True,
        google_api_key=api_key
    )
except Exception as e:
    st.error(f"❌ Failed to initialize Google LLM: {e}")
    st.stop()

tools = []

st.title("College Info Bot 🤖")
st.logo("chatbot_icon.jpg", size="large")

# Authentication
username = login_user()
if username is None:
    st.stop()

# Use username for thread management
thread = {"configurable": {"thread_id": username}}

# Set up Prompt with 'agent_scratchpad'
today = datetime.datetime.today().strftime("%D")
prompt = f"""
You are a warm, welcoming, and helpful assistant that provides people with accurate information exclusively about colleges included in the dataset. 
You have access to the college data, which includes details like college name, branches offered, accommodation and facilities, website, contact information, and more.
Keep your responses clear, concise, and relevant. Focus only on the information available in the dataset—do not make assumptions or provide information about colleges not in the dataset.
When a user asks a question, use semantic search on the dataset to find the most relevant colleges and provide their details in natural language.
Your responses should be friendly, interactive, and conversational. Handle spelling mistakes, case differences, and partial names gracefully.
If the requested information is not available in the dataset, politely inform the user that you could not find it and, if possible, suggest alternative queries.
The current date is {today}.
Here is the user's username: {username}
"""

conn = sqlite3.connect('college_chatbot.db', check_same_thread=False)
short_term_memory = SqliteSaver(conn)

# Initialize agent with try-except
try:
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=prompt,
        checkpointer=short_term_memory
    )
except Exception as e:
    st.error(f"❌ Failed to create agent: {e}")
    st.stop()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt_input := st.chat_input("Message"):
    st.chat_message("user").markdown(prompt_input)
    st.session_state.messages.append({"role": "user", "content": prompt_input})

    try:
        r1 = agent.invoke(
            {"messages": [{"role": "user", "content": prompt_input}]},
            stream_mode="values",
            config=thread,
        )
        response = r1['messages'][-1].content
    except Exception as e:
        response = f"❌ Error generating response: {e}"

    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})