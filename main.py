import os
from fastapi import FastAPI, File, UploadFile, Form
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointIdsList

from rag_pipeline import build_graph
from ai_news_search import build_workflow


app = FastAPI()

@app.post("/query")
async def query_qa(querys: str = Form(...)):
    print(f'接收到訊息：{querys}')
    g = build_graph()
    thinking_budget_value = 0
    res = g.invoke(
        {"question": querys},
        config = {"thinking_budget": thinking_budget_value}
    )
    
    print(f"Response with thinking_budget={thinking_budget_value}")
    print(res['answer'])
    
    return res['answer']

@app.post("/news")
async def query_qa(news_topic : str = Form(...)):
    print('執行新聞搜尋工作流...')
    g = build_workflow()
    res = g.invoke({'topic': news_topic})
    print(f"Response: \n{res['summary']}")
    return res['summary']

@app.get("/")
async def main():
    return 'JJC RAG系統'
