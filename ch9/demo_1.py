from pydantic import BaseModel,Field
from typing import Dict,List
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import json
import bigmodel
llm = bigmodel.llm

class ReviewResult(BaseModel):
    review_score : int = Field(default=5,description="对草稿的评审结果，按要求进行评分，总分从1-10分，分数越高草稿撰写的越好")
    review_reason : str = Field(default="",description="提供对你的状态的清楚解释，如果发现任何问题则引用具体问题")

# 定义状态类
class AgentState(BaseModel):
    """Agent之间共享的状态"""
    user_input: str  = Field(default="",description="用户输入的主题")
    draft_text: str  = Field(default="",description="生成者创建的草稿")
    review_output: ReviewResult = Field(default=None,description="审核者的评审结果")

generator_prompt = PromptTemplate.from_template(
    """ 你是一个专业的内容创作者，擅长撰写关于各种主题的简短、信息丰富的段落。
        请根据以下规则完成创作/修改：
        1. 如果没有提供已有草稿（draft_text为空）：基于用户主题撰写一段简短、信息丰富的内容（100-150字）；
        2. 如果有已有草稿和审核意见（review_output非空）：
           - 首先阅读已有草稿和审核意见review_output,其中包含（评分：review_score，理由：review_reason）；
           - 严格按照审核意见修改草稿，解决指出的问题；
           - 保留原有内容的核心信息，仅优化问题部分，保持100-150字；
        3. 内容需贴合主题，语言通俗易懂，符合儿童成长相关的表达习惯（如主题涉及儿童）。
        
        用户主题：{user_input}
        已有草稿（若无则忽略）：{draft_text}
        审核意见（若无则忽略）：{review_output}  
    """)
generator_agent = generator_prompt | llm | StrOutputParser()


reviewer_prompt = PromptTemplate.from_template("""
你是一个细致的事实核查员。你的任务要求如下：
1. 阅读提供的文本。
2. 仔细验证所有声明的事实准确性。
3. 你的最终输出必须是包含两个键的JSON格式：
    - "review_score": 整数型，"对草稿的评审结果，按要求进行评分，总分从1-10分，分数越高草稿撰写的越好"。
    - "review_reason": 字符串，提供对你的状态的清楚解释，如果发现任何问题则引用具体问题。

你的任务如下：
    请审核以下文本：\n{draft_text}
""")
reviewer_agent = reviewer_prompt | llm.with_structured_output(ReviewResult)

# 定义生成者节点
def generator_node(state: AgentState) -> AgentState:
    """生成者Agent：创建初始草稿"""
    if state.draft_text == "":
        print(">>> 生成者Agent正在创建草稿...")
    else:
        print(">>> 生成者Agent正在根据评审意见重建草稿...")
    draft = generator_agent.invoke({"user_input": state.user_input,"draft_text": state.draft_text,"review_output": state.review_output})
    print(f"生成的草稿：\n{draft}\n")
    return {"draft_text": draft}

# 定义审核者节点
def reviewer_node(state: AgentState) -> AgentState:
    """审核者Agent：审核草稿内容"""
    print(">>> 审核者Agent正在审核草稿...")
    review = reviewer_agent.invoke({"draft_text": state.draft_text})
    print(f"审核结果：评分{review.review_score}分，理由：{review.review_reason}\n")
    return {"review_output": review}

def route_node(state: AgentState) -> AgentState:
    review_score = int(state.review_output.review_score)
    if review_score >= 8:
        print(f">>> 审核分数{review_score}分（≥8），内容达标，流程结束")
        return "end"  # 审核通过，结束流程
    else:
        print(f">>> 审核分数{review_score}分（<8），需返回生成节点重写")
        return "generator_node"  # 审核不通过，返回生成节点重写

graph_builder = StateGraph(AgentState).add_node(generator_node).add_node(reviewer_node)
graph_builder.set_entry_point("generator_node")
graph_builder.add_edge("generator_node","reviewer_node")
graph_builder.add_conditional_edges("reviewer_node",route_node,{"end":END,"generator_node":"generator_node"})
graph = graph_builder.compile()

test_topic = "儿童成长最重要的是什么？"
reply = graph.invoke({"user_input": test_topic})
print(reply)
