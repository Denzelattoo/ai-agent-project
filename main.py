import os
from fastapi import FastAPI
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
from models import Base, Document
from pydantic import BaseModel
from embeddings import get_embedding
from rag_chain import generate_answer



load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

Base.metadata.create_all(bind=engine)

app = FastAPI()

class SearchQuery(BaseModel):
    query: str
    limit: int = 3

class DocumentCreate(BaseModel):
    title: str
    content: str

@app.get("/")
def root():
    return {"message": "API работает"}
@app.get("/health")
def health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception as e:
        return {"status": "error", "database": str(e)}

@app.post("/documents")
def create_document(document: DocumentCreate):
    session = SessionLocal()
    try:
        embedding = get_embedding(document.content)
        new_doc = Document(
            title=document.title,
            content=document.content,
            embedding=embedding
        )
        session.add(new_doc)
        session.commit()
        session.refresh(new_doc)
        return {"id": new_doc.id, "title": new_doc.title, "content": new_doc.content}
    finally:
        session.close()

@app.get("/documents")
def list_documents():
    session = SessionLocal()
    try:
        docs = session.query(Document).all()
        return [{"id": d.id, "title": d.title, "content": d.content} for d in docs]
    finally:
        session.close()

@app.post("/search")
def search_documents(search: SearchQuery):
    session = SessionLocal()
    try:
        query_embedding = get_embedding(search.query)
        distance = Document.embedding.cosine_distance(query_embedding).label("distance")
        results = (
            session.query(Document, distance)
            .filter(Document.embedding.isnot(None))
            .order_by(distance)
            .limit(search.limit)
            .all()
        )
        return [
            {
                "id": doc.id,
                "title": doc.title,
                "content": doc.content,
                "distance": round(dist, 4)
            }
            for doc, dist in results
        ]
    finally:
        session.close()

@app.post("/ask")
def ask(search: SearchQuery):
    session = SessionLocal()
    try:
        query_embedding = get_embedding(search.query)
        distance = Document.embedding.cosine_distance(query_embedding).label("distance")
        results = (
            session.query(Document, distance)
            .filter(Document.embedding.isnot(None))
            .order_by(distance)
            .limit(search.limit)
            .all()
        )
        documents_text = [doc.content for doc, dist in results]

    
        if not documents_text:
            return {"answer": "В базе нет документов для ответа на этот вопрос."}
    
        answer = generate_answer(search.query, documents_text)

        return {"answer": answer,
                "sources": [{"id": doc.id, "title": doc.title} for doc, dist in results]}


    finally:
        session.close()