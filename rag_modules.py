from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI

from langchain_core.callbacks import CallbackManager
from langchain.callbacks.tracers.langchain import LangChainTracer

COLLECTION_NAME = 'FoodSafetyLaw2'
QDRANT_URL="http://192.168.0.113:6333"



callback_manager = CallbackManager([LangChainTracer()])

# 向量資料庫與嵌入模型
def init_qdrant():
    vstore = Qdrant(
        client = QdrantClient(url=QDRANT_URL),
        collection_name = COLLECTION_NAME,
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            callbacks=callback_manager
        )
    )
    print('Qdrant Initialized.')
    return vstore

def init_llm_gemini() -> GoogleGenerativeAI:
    """
    ## 說明
    * Google Gemini LLM的輸出invoke結果直接取得回應內容string，不需要加上.content屬性
    * 例如：response = llm.invoke(messages) => response
    """
    llm = GoogleGenerativeAI(
        model="gemini-2.5-flash",
        callbacks=callback_manager
    )
    print('LLM Initialized.')
    return llm

def init_llm_openai() -> ChatOpenAI:
    """
    ## 說明
    * OpenAI LLM的輸出invoke結果要加上.content屬性才能取得回應內容string
    * 例如：response = llm.invoke(messages) => response.content
    """
    llm = ChatOpenAI(model="gpt-4.1-nano", callbacks=callback_manager)
    print('LLM Initialized.')
    return llm