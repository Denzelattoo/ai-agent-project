from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
import asyncio
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
from models import Document
from embeddings import get_embedding


load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

server = Server("ai-agent-documents")

@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="search_documents",
            description="Ищет документы в базе знаний по смыслу запроса. Используй, когда нужно найти информацию по теме.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Текст запроса для поиска"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Сколько документов вернуть максимум",
                        "default": 3
                    }
                },
                "required": ["query"]
            }
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "search_documents":
        query = arguments["query"]
        limit = arguments.get("limit", 3)

        session = SessionLocal()
        try:
            query_embedding = get_embedding(query)
            distance = Document.embedding.cosine_distance(query_embedding).label("distance")
            results = (
                session.query(Document, distance)
                .filter(Document.embedding.isnot(None))
                .order_by(distance)
                .limit(limit)
                .all()
            )
            if not results:
                return [TextContent(type="text", text="Документы не найдены.")]

            output = "\n\n".join(
                f"[{doc.title}]: {doc.content}" for doc, dist in results
            )
            return [TextContent(type="text", text=output)]
        finally:
            session.close()

    raise ValueError(f"Неизвестный инструмент: {name}")

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())

    