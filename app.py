import streamlit as st
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

##Langsmith Tracking 

langchain_api_key = os.getenv("LANGCHAIN_API_KEY")

if langchain_api_key:
    os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
os.environ['LANGCHAIN_TRACING_V2']="true"
os.environ["LANGCHAIN_PROJECT"]="Simple Q&A ChatBot with OpenAi"

##Prompt Template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please response to the use queries"),
        ("user","Question:{question}")
    ])

def generate_response(question, api_key, llm, temperature, max_tokens):

    model = ChatGroq(
        model=llm,
        groq_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens
    )

    output_parser = StrOutputParser()

    chain = prompt | model | output_parser

    answer = chain.invoke({
        "question": question
    })

    return answer

# Title of the application
st.title("Enhanced Q&A Chatbot with Groq AI")

# Sidebar for settings
st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter your Groq API Key:",
    type="password",
    value=os.getenv("GROQ_API_KEY", "")
)

# Dropdown to select Groq model
llm = st.sidebar.selectbox(
    "Select a Groq Model:",
    ["openai/gpt-oss-20b"]
)

# Adjust response parameters
temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.7
)

max_tokens = st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=300,
    value=150
)

# Main interface for user input
st.write("Go ahead and ask any question!")

user_input = st.text_input("You:")

# Generate response when user enters a question
if user_input:
    response = generate_response(
        user_input,
        api_key,
        llm,
        temperature,
        max_tokens
    )

    st.write(response)

else:
    st.write("Please provide a query.")