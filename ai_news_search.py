from dotenv import load_dotenv
"""
Load ENV variables from a .env file.
"""
load_dotenv()
# AI 技術新聞摘要生成器
# 功能：搜尋「學術論文」與「產業技術」網站的最新內容並自動摘要

from langchain.chat_models import ChatOpenAI
from langchain.tools.tavily_search import TavilySearchResults
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph
from typing_extensions import TypedDict
from typing import TypedDict, List

# from langchain_core.callbacks import CallbackManager
# from langsmith import traceable
# from langchain.callbacks.tracers.langchain import LangChainTracer

from rag_modules import init_llm_openai

# callback_manager = CallbackManager([LangChainTracer()])


# 初始化 LLM 與搜尋工具
llm = init_llm_openai()
search_tool = TavilySearchResults(k=5,max_results=5)

# 定義搜尋主題與網站清單（人工智慧最新動態）
SEARCH_TOPICS = [
    "arXiv AI 最新論文",
    "Papers with Code 最新發表",
    "OpenReview AI paper",
    "OpenAI Blog",
    "Hugging Face Blog",
    "DeepMind Blog",
    "Anthropic Blog",
    "Meta AI Blog",
    "Google DeepMind Research",
    "NVIDIA Research Blog"
]

# State Schema（僅記錄摘要結果）
class NewsState(TypedDict):
    topic: str  # 搜尋主題
    results: List[dict]  # 搜尋結果列表
    summary: str  # 最終摘要內容

# 搜尋節點：多主題查詢合併
def search_all(state: NewsState):
    results = search_tool.invoke({"query": state["topic"]})
    state["results"] = results
    return state


# 摘要節點：整理為單一摘要內容
def summarize_results(state: NewsState):
    if "results" not in state or not state["results"]:
        return {"summary": "⚠️ 無搜尋結果，請確認搜尋工具是否失敗或無結果"}

    articles = state["results"]
    combined_content = "\n\n".join(
        f"標題：{a.get('title', '')}\n內容：{a.get('content', '')}\n網址：{a.get('url', '')}"
        for a in articles
    )

    prompt = ChatPromptTemplate.from_template("""
    以下是來自各大 AI 技術平台的最新研究與新聞內容，將所有的內容總結成中文的摘要技術報告。

    {content}

    使用格式：
    ---
    ## 每則以 "【網站/主題】" 開頭
    - 提及主要技術名詞與亮點
    - [文章標題](網址)
    - 文章發佈日期時間
    ---

    開始摘要：
    """)
    
    final_prompt = prompt.format_prompt(content=combined_content)
    response = llm.invoke(final_prompt.to_string())
    # print(response.content)
    return {**state,"summary": response.content}


# 定義 LangGraph 工作流
def build_workflow():
    workflow = StateGraph(NewsState)
    workflow.add_node("search", RunnableLambda(search_all))
    workflow.add_node("summarize", RunnableLambda(summarize_results))

    workflow.set_entry_point("search")
    workflow.add_edge("search", "summarize")
    workflow.set_finish_point("summarize")
    return workflow.compile()