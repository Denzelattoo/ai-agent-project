import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langfuse.callback import CallbackHandler

load_dotenv()

langfuse_handler = CallbackHandler(
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)

llm = ChatOllama(model = 'qwen2.5:7b-instruct-q4_K_M', temperature = 0.3)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Ты — ассистент, который отвечает на вопросы, используя только предоставленный контекст. Если в контексте нет ответа — честно скажи, что не знаешь, не выдумывай."),
    ("human", "Контекст:\n{context}\n\nВопрос: {question}")
])

chain = prompt | llm

def generate_answer(question: str, documents: list[str]) -> str:
    context = "\n\n".join(documents)
    response = chain.invoke(
        {"context": context, "question": question},
        config={"callbacks": [langfuse_handler]}
    )
    return response.content


