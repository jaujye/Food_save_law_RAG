import os
import re
from dotenv import load_dotenv
"""
Load ENV variables from a .env file.
"""
load_dotenv()

from langgraph.graph import StateGraph, START, END
from langchain.prompts import (
    ChatPromptTemplate,
    PromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
)
from langchain_core.callbacks import CallbackManager
from langsmith import traceable
from langchain.callbacks.tracers.langchain import LangChainTracer
from typing_extensions import TypedDict
from typing import TypedDict, List
from rag_modules import init_qdrant, init_llm_gemini, init_llm_openai


callback_manager = CallbackManager([LangChainTracer()])




"""
Models Initialize
"""
llm = init_llm_openai()
vstore = init_qdrant()


"""
Prompt Template
"""
def make_message(role: str, template: str, variables: list = []):
    """
    ## Args
        * role = `system` | `human` | `ai` :str
        * template = 傳入prompt template : str
        * variables = user參數(invoke()內傳入的參數) : list
    ## Returns
        * 三種 messages的 Template Class
        * 使用方式： ChatPromptTemplate ([ make_message(), make_message(), ... ]) => ChatPromptTemplate
    -> SystemMessagePromptTemplate | HumanMessagePromptTemplate | AIMessagePromptTemplate
    """
    prompt = PromptTemplate(input_variables=variables, template=template)
    
    if role == "system":
        return SystemMessagePromptTemplate(prompt=prompt)
    elif role == "human":
        return HumanMessagePromptTemplate(prompt=prompt)
    elif role == "ai":
        return AIMessagePromptTemplate(prompt=prompt)
    else:
        raise ValueError(f"Unsupported role: {role}")

judge_prompt_template = """
        你是一個問題分類助手，判斷下列問題是否與食品相關且是否需要根據資料庫文件進行檢索才能回答。
        問題: {question}
        請回答：是 或 否
""".strip()

legal_prompt = """
        你是一個專業的食品安全顧問，使用者會輸入一個問題，系統會自動從法規資料庫中查出相關資料提供給你參考，以下是你查到的資料：
        -------------------------
        【法規資料】
        {context}  
        -------------------------
        根據上述你由系統中查到的資料，用清楚、專業且易於理解的方式回答下列問題（若資料不足請誠實回答）：

        【使用者的問題】：{question}

        ⚠️ 僅根據提供的內容作答，不要臆測或杜撰資訊。
        ⚠️ 若你無法確認或資料不足，回覆：「根據目前查到的資料，無法給出具體建議，建議諮詢食品安全專家。」

        你的回答：""".strip()
        
        
"""
Chains Initialize
"""

judge_prompt = ChatPromptTemplate([make_message('system',judge_prompt_template,['question'])])
default_prompt = ChatPromptTemplate([make_message('human',"{question}",['question'])])
print('Chains Initialized.')


"""
Graph Initialize
"""
class AgentState(TypedDict):
    question: str
    is_rag: bool
    answer: str
    sources: List[dict]
    documents: List[dict]

@traceable(name="初始分類節點")
def classify(state):
    chain = (judge_prompt | llm).with_config(callbacks=callback_manager)
    ans = chain.invoke({"question": state["question"]},config = {"thinking_budget": 0})
    return {**state,"is_rag": "是" in ans.content}

@traceable(name="直接回答節點")
def run_direct(state):
    chain = (default_prompt | llm).with_config(callbacks=callback_manager)
    result = chain.invoke({"question": state["question"]},config = {"thinking_budget": 0})
    return {**state,"answer": result.content}

@traceable(name="向量資料庫查詢節點")
def embed_retriever(state):
    query = state["question"]
    docs = vstore.similarity_search(query=query, k=3)
    return {**state, "documents": docs}

@traceable(name="專業回答節點")
def llm_response(state):
    docs = state["documents"]
    question = state["question"]
    context = "\n---\n".join([f"第{doc.metadata['條號']}條：{doc.metadata['內文']}" for doc in docs])

    prompt = ChatPromptTemplate([make_message('system',legal_prompt,['question'])])
    chain = (prompt | llm).with_config(callbacks=callback_manager)
    response = chain.invoke({"question": question, "context": context})
    return {**state,"answer": response.content}

print('Graph Initialized.')



def build_graph():
    graph = StateGraph(AgentState)
    # 加入代理節點
    graph.add_node("classify", classify)
    graph.add_node("direct", run_direct)    
    graph.add_node("embed_retriever", embed_retriever)
    graph.add_node("llm_response", llm_response)
    
    # 建立初始與結束流程
    graph.set_entry_point("classify")
    graph.add_conditional_edges("classify", lambda state: "embed_retriever" if state["is_rag"] else "direct")
    graph.add_edge("direct", END)
    
    graph.add_edge("embed_retriever", "llm_response")
    graph.add_edge("llm_response", END)
    
    return graph.compile()