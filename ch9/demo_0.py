from typing_extensions import TypedDict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END, START

# --- 初始化llm ---
import bigmodel

llm = bigmodel.llm  # 确保bigmodel.llm是有效的ChatModel实例（如ChatOpenAI）


# 1. 定义整个工作流共享的状态（适配足球场景，字段语义替换）
class SportsState(TypedDict, total=False):  # 重命名为运动场景状态类
    """定义足球技能提升工作流的共享状态"""
    student_profile: str  # 球员档案（替换原学生档案）
    analysis_report: str  # 足球技能薄弱点分析（替换原数学薄弱点）
    resource_list: str    # 足球训练资源推荐（替换原数学学习资源）
    learning_plan: str    # 足球训练计划（替换原数学学习计划）
    final_letter: str     # 给家长的足球训练沟通信（替换原数学家长信）


# --- 定义每个智能体（节点）的逻辑（足球场景） ---
# 足球技能分析师节点
analyst_prompt = ChatPromptTemplate.from_template("""
你是一位经验丰富的青少年足球教练（专注8-10岁儿童）。请仔细分析以下小球员档案，找出该球员在足球技能上最需要关注的2-3个薄弱点。
球员档案：
{student_profile}

请以清晰、简洁的要点形式列出这些薄弱点，并简要说明理由（结合年龄特点）。
""")
analyst_chain = analyst_prompt | llm | StrOutputParser()


def analyst_node(state: SportsState) -> SportsState:
    """足球技能分析师节点：分析球员薄弱点并更新状态"""
    print("--- 节点：足球技能分析师正在工作 ---")
    analysis = analyst_chain.invoke({"student_profile": state['student_profile']})
    return {"analysis_report": analysis}


# 足球训练资源研究员节点
researcher_prompt = ChatPromptTemplate.from_template("""
你是一位青少年足球训练资源专家。针对以下小球员的足球技能薄弱点，推荐3-4种不同类型的、适合8-10岁儿童的免费训练资源。

技能薄弱点：
{analysis_report}

资源类型可以包括：趣味足球训练视频（适合家庭练习）、亲子足球小游戏、基础技能训练图解、线上足球教学小程序等。
请为每个资源提供简短描述，并说明为什么适合这个孩子。
""")
researcher_chain = researcher_prompt | llm | StrOutputParser()


def researcher_node(state: SportsState) -> SportsState:
    """足球资源研究员节点：推荐训练资源并更新状态"""
    print("--- 节点：足球训练资源研究员正在工作 ---")
    resources = researcher_chain.invoke({"analysis_report": state['analysis_report']})
    return {"resource_list": resources}


# 足球训练计划设计师节点
designer_prompt = ChatPromptTemplate.from_template("""
你是一位儿童足球训练计划设计师（专注8-10岁）。请根据以下训练资源，为该小球员设计一周（周一至周五）的足球技能提升计划。

可用训练资源：
{resource_list}

计划要求：
1. 每天训练时间不超过30分钟（适合课后家庭练习）。
2. 结合趣味游戏形式，避免枯燥的重复训练。
3. 计划难度循序渐进，兼顾孩子的兴趣和成就感。
4. 请以清晰的每日任务列表形式呈现，标注每项任务的核心训练目标。
""")
designer_chain = designer_prompt | llm | StrOutputParser()


def designer_node(state: SportsState) -> SportsState:
    """足球训练计划设计师节点：制定训练计划并更新状态"""
    print("--- 节点：足球训练计划设计师正在工作 ---")
    plan = designer_chain.invoke({"resource_list": state['resource_list']})
    return {"learning_plan": plan}


# 家长沟通专员节点（足球场景）
communicator_prompt = ChatPromptTemplate.from_template("""
你是一位擅长与青少年球员家长沟通的足球顾问。请将以下一周足球训练计划，转化为一封温暖、清晰且易于理解的信，发送给球员的家长。

一周足球训练计划：
{learning_plan}

在信中，请：
1. 首先肯定孩子对足球的热爱和现有基础。
2. 用通俗的语言解释训练计划的核心目标（对应孩子的技能薄弱点）。
3. 给予家长陪伴孩子训练的小建议（比如如何鼓励、如何控制训练强度）。
4. 全文保持积极、鼓励的语气，强调“兴趣优先”的原则。
""")
communicator_chain = communicator_prompt | llm | StrOutputParser()


def communicator_node(state: SportsState) -> SportsState:
    """家长沟通专员节点：撰写足球训练沟通信并更新状态"""
    print("--- 节点：家长沟通专员正在工作 ---")
    letter = communicator_chain.invoke({"learning_plan": state['learning_plan']})
    return {"final_letter": letter}

# --- 使用 LangGraph 构建足球技能提升工作流 ---
graph_builder = StateGraph(SportsState)

# 添加节点
graph_builder.add_node("analyst", analyst_node)
graph_builder.add_node("researcher", researcher_node)
graph_builder.add_node("designer", designer_node)
graph_builder.add_node("communicator", communicator_node)

# 定义执行顺序
graph_builder.add_edge(START, "analyst")
graph_builder.add_edge("analyst", "researcher")
graph_builder.add_edge("researcher", "designer")
graph_builder.add_edge("designer", "communicator")
graph_builder.add_edge("communicator", END)

# 编译工作流
app = graph_builder.compile()

if __name__ == "__main__":



    # 初始输入：8-10岁小球员的足球档案
    initial_state = {
        "student_profile": """
        球员姓名：小明
        年龄：9岁
        足球基础：接触足球1年，每周参加校队训练1次。
        近期表现：
        1. 带球时变向不灵活，容易被抢断（脚下控球稳定性不足）；
        2. 传球时力度控制不好，短传经常偏离队友；
        3. 对足球的兴趣很高，喜欢和小伙伴踢比赛，但耐力一般。
        性格特点：活泼好动，喜欢游戏化的训练方式，怕枯燥。
        """
    }

    # 执行工作流
    print("\n## 启动智能体驱动的青少年足球技能提升团队... ##")
    try:
        final_state = app.invoke(initial_state)
        print("\n------------------\n")
        print("## 给家长的足球训练沟通信 ##")
        print(final_state['final_letter'])
    except Exception as e:
        print(f"\n发生意外错误：{e}")
        import traceback
        traceback.print_exc()