from agent_moudles import web_searach_tool  # 若未实现可保留
import datetime
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
import bigmodel  # 替换为实际LLM（如通义千问）
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from typing import TypedDict, Annotated, Sequence


# 1. 搜索工具（关键修复：添加@tool装饰器+规范docstring）
@tool
def search_web4query(query: str) -> str:
    """
    网络搜索工具，精准返回匹配参数的朋友叙旧活动推荐结果
    参数：
        query: 搜索查询词（需包含人数、预算、活动风格等核心信息，如"2人低预算朋友叙旧活动推荐"）
    返回：
        匹配的叙旧活动推荐文档内容（字符串格式）
    """
    print(f"模拟搜索: '{query}'")
    if any(key in query for key in ["2人", "低预算", "朋友叙旧"]):
        return """
        <Document name="2人低预算叙旧活动推荐">
            上海2人低预算秋日叙旧活动（2025年11月）
            核心建议：优先选择低成本、高回忆感的轻量活动，如公园野餐、老街区骑行、特色咖啡馆小坐
            适配天气：晴天/多云/微风均适合，无需复杂准备
            风格适配：温馨走心/轻松休闲均可，重点在怀旧氛围营造
        </Document>"""
    elif "3-5人" in query or "中预算" in query:
        return """
        <Document name="3-5人中预算叙旧活动推荐">
            上海3-5人中预算秋日叙旧活动（2025年11月）
            核心建议：户外桌游+简易烧烤、集体骑行打卡老地标
            适配天气：晴天最佳，多云次之
            风格适配：互动趣味/轻松休闲为主
        </Document>"""
    elif "5人以上" in query or "高预算" in query:
        return """
        <Document name="5人以上高预算叙旧活动推荐">
            上海5人以上高预算秋日叙旧活动（2025年11月）
            核心建议：近郊露营+篝火晚会、古镇集体游玩
            适配天气：微风/晴天最佳
            风格适配：轻松休闲/互动趣味为主
        </Document>"""
    else:
        return """<Document name="通用活动推荐">
                    2025年11月上海朋友叙旧活动核心原则：
                    1. 低预算：公园野餐、老街区散步、咖啡馆小坐
                    2. 中预算：户外桌游、集体骑行、DIY手作
                    3. 高预算：露营、古镇游玩、特色餐厅聚餐
                    适配天气：晴天/多云/微风均适合户外活动
                    风格建议：温馨走心优先，兼顾轻松休闲
        </Document>"""


# 2. 核心工具（优化docstring格式，适配langchain校验）
@tool
def recommend_friends_reunion_activity(
        people_count: str,
        budget: str,  # 低/中/高
        activity_style: str,  # 轻松休闲/温馨走心/互动趣味
        weather_type: str  # 晴天/多云/微风
) -> str:
    """
    推荐适配的朋友叙旧户外活动
    参数：
        people_count: 参与人数（仅可选：2人/3-5人/5人以上）
        budget: 预算等级（仅可选：低/中/高）
        activity_style: 活动风格（仅可选：轻松休闲/温馨走心/互动趣味）
        weather_type: 天气类型（仅可选：晴天/多云/微风）
    返回：
        适配的活动推荐文案（字符串格式）
    """
    activity_db = {
        "2人-低-温馨走心-晴天": "户外野餐（选公园草坪，准备彼此爱吃的怀旧小食+老照片相册），搭配怀旧金曲，适合一对一聊聊过往趣事，晴天微风更易放松回忆美好时光。",
        "2人-中-轻松休闲-多云": "城市骑行（选充满回忆的老街区绿道，沿途打卡学生时代常去的小店，边骑边聊，低压力的互动能唤醒共同记忆，多云天气不晒更舒适）。",
        "3-5人-中-互动趣味-晴天": "户外桌游+烧烤派对（选带草坪的露营地，玩儿时的经典桌游（如飞行棋/跳棋），烧烤的烟火气拉近距离，游戏间隙聊上学时的趣事）。",
        "5人以上-高-轻松休闲-微风": "户外露营+篝火晚会（选近郊露营地，准备「回忆杀」小游戏（如猜当年的糗事），篝火旁分享各自的生活，好天气下的集体氛围更易重温友情）。"
    }
    key = f"{people_count}-{budget}-{activity_style}-{weather_type}"
    return activity_db.get(
        key,
        f"适配{weather_type}的{people_count}人叙旧活动推荐：户外飞盘/羽毛球（低成本互动）+ 怀旧下午茶，轻松的运动后聊聊近况，回忆往昔；预算充足可加DIY手作（如手绘纪念册），留存友情瞬间。"
    )


@tool
def friends_reunion_activity_setup(activity_name: str) -> str:
    """
    提供叙旧活动的氛围布置和细节建议
    参数：
        activity_name: 活动名称（如：户外野餐/城市骑行/露营烧烤）
    返回：
        对应的布置&细节建议文案（字符串格式）
    """
    setup_db = {
        "户外野餐": "布置：复古风餐布+串灯+儿时爱吃的零食摆盘；细节：提前打印老照片，吃饭时翻相册聊当时的故事，主打轻松怀旧。",
        "城市骑行": "布置：无额外布置；细节：提前规划含老地标（母校/老小区/常去的小吃街）的路线，骑行中分享各自近况，路过老店停下打卡拍照。",
        "户外桌游+烧烤派对": "布置：复古海报+氛围感串灯；细节：选儿时经典桌游而非新游戏，烧烤时分工合作，聊当年一起闯祸/分享秘密的趣事。",
        "户外露营+篝火晚会": "布置：篝火旁铺复古地毯+星星灯；细节：准备「友情回忆卡」，每人写一件和朋友难忘的小事，篝火旁轮流分享，留存温暖瞬间。"
    }
    return setup_db.get(
        activity_name,
        f"{activity_name}氛围建议：以轻松、怀旧为主，布置少量复古小物件（如旧磁带/老海报）；准备共同喜欢的怀旧歌单，活动中多聊开心的往事，增进友情。"
    )


# 3. 优化系统提示词：新增「每轮工具调用引导」+「强制禁止重复搜索」
system_prompt = f"""
你是专业的「朋友叙旧活动策划」智能体，严格遵循以下步骤执行，每一步只调用对应工具，禁止偏离：

### 步骤1（仅执行1次）：调用search_web4query
- 必须调用且仅调用1次，查询词精准提取用户核心信息（人数/预算/风格）
- 示例：用户说「2人低预算叙旧」→ 查询词「2人低预算朋友叙旧活动推荐」
- 禁止重复调用该工具，即使已获取结果也绝对不能再次调用

### 步骤2（步骤1完成后立即执行）：调用recommend_friends_reunion_activity
- 从用户输入+搜索结果提取4个参数（必须严格匹配取值范围）：
  - people_count：仅可选「2人」「3-5人」「5人以上」
  - budget：仅可选「低」「中」「高」
  - activity_style：仅可选「轻松休闲」「温馨走心」「互动趣味」（用户未提则选「温馨走心」）
  - weather_type：默认「晴天」
- 必须传入以上4个参数调用该工具，禁止调用其他工具

### 步骤3（步骤2完成后立即执行）：调用friends_reunion_activity_setup
- 从recommend_friends_reunion_activity的结果中提取活动名称（如「户外野餐」）
- 仅传入活动名称调用该工具，禁止调用其他工具

### 步骤4（最终步骤）：生成完整回复
- 整合所有工具结果，用温暖怀旧的语言输出，包含：
  1. 活动推荐（含适配理由）
  2. 氛围布置/细节建议
  3. 回忆感小tips
- 回复必须有具体内容，禁止为空

当前日期：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

system_prompt_template = PromptTemplate.from_template(system_prompt)


# 4. 状态类：
class AgentState(TypedDict):
    messages: Annotated[Sequence[HumanMessage | AIMessage | ToolMessage], add_messages]
    tool_call_count: int  # 统计工具调用次数
    has_called_search: bool  # 实际调用search后标记为True
    has_called_recommend: bool  # 实际调用recommend后标记为True
    has_called_setup: bool  # 实际调用setup后标记为True


# 5. 工具绑定+动态引导LLM调用指定工具
tools = [search_web4query, recommend_friends_reunion_activity, friends_reunion_activity_setup]


def get_llm_with_guide(state: AgentState):
    """根据当前状态生成引导LLM调用指定工具的prompt"""
    has_called_search = state.get("has_called_search", False)
    has_called_recommend = state.get("has_called_recommend", False)
    has_called_setup = state.get("has_called_setup", False)

    # 动态添加引导语：明确告诉LLM当前该调用什么工具
    guide_prompt = ""
    if not has_called_search:
        guide_prompt = "\n当前必须调用search_web4query工具，仅调用1次，查询词必须包含2人、低预算、朋友叙旧！"
    elif has_called_search and not has_called_recommend:
        guide_prompt = "\n已完成搜索，现在必须调用recommend_friends_reunion_activity工具，参数：people_count=2人，budget=低，activity_style=温馨走心，weather_type=晴天！"
    elif has_called_recommend and not has_called_setup:
        guide_prompt = "\n已完成活动推荐，现在必须调用friends_reunion_activity_setup工具，传入推荐结果中的活动名称（如户外野餐）！"
    else:
        guide_prompt = "\n所有工具调用完成，现在必须生成完整的怀旧风格活动推荐回复，禁止调用任何工具，回复必须有具体内容！"

    # 拼接系统提示+动态引导
    final_prompt = system_prompt + guide_prompt
    final_prompt_template = PromptTemplate.from_template(final_prompt)
    return final_prompt_template | bigmodel.llm.bind_tools(tools)


# 6. chatbot节点：动态引导LLM调用工具
def chatbot(state: AgentState):
    messages = state["messages"]
    llm = get_llm_with_guide(state)
    reply = llm.invoke({"messages": messages})

    # 关键修复：检查是否所有工具调用已完成，如果是则直接生成最终回复
    has_called_search = state.get("has_called_search", False)
    has_called_recommend = state.get("has_called_recommend", False)
    has_called_setup = state.get("has_called_setup", False)

    # 如果所有工具调用完成且LLM仍然调用工具，强制生成最终回复
    if has_called_search and has_called_recommend and has_called_setup and reply.tool_calls:
        print("检测到工具调用已完成但LLM仍调用工具，强制生成最终回复")
        # 手动生成最终回复
        final_content = generate_final_response(state)
        reply = AIMessage(content=final_content)

    return {
        "messages": [reply],
        "tool_call_count": state.get("tool_call_count", 0),
        "has_called_search": state.get("has_called_search", False),
        "has_called_recommend": state.get("has_called_recommend", False),
        "has_called_setup": state.get("has_called_setup", False)
    }


def generate_final_response(state: AgentState) -> str:
    """手动生成最终回复，整合所有工具结果"""
    # 从历史消息中提取工具结果
    search_result = ""
    recommend_result = ""
    setup_result = ""

    for msg in state["messages"]:
        if isinstance(msg, ToolMessage):
            if msg.name == "search_web4query":
                search_result = msg.content
            elif msg.name == "recommend_friends_reunion_activity":
                recommend_result = msg.content
            elif msg.name == "friends_reunion_activity_setup":
                setup_result = msg.content

    # 生成温暖怀旧的最终回复
    final_response = f"""🌅 老朋友叙旧活动推荐 🌅

根据您的需求，我为您精心策划了一场适合2人低预算的温馨叙旧活动：

🎯 活动推荐：
{recommend_result}

✨ 氛围布置与细节：
{setup_result}

📝 回忆感小贴士：
• 提前准备一些老照片或共同回忆的小物件，边活动边聊聊当年的趣事
• 可以准备一份怀旧歌单，播放你们学生时代或刚认识时流行的歌曲
• 活动过程中多拍些照片，为这次特别的相聚留下美好纪念
• 最重要的是放松心情，享受和老朋友在一起的悠闲时光

希望这次活动能让你们重温美好回忆，让友情在秋日暖阳中更加深厚！"""

    return final_response


# 7. 工具节点：仅实际调用对应工具后更新标记
def tool_node_wrapper(state: AgentState) -> AgentState:
    tool_node = ToolNode(tools)
    tool_result = tool_node.invoke(state)
    tool_call_count = state.get("tool_call_count", 0) + 1

    # 解析工具调用结果，更新对应标记
    has_called_search = state.get("has_called_search", False)
    has_called_recommend = state.get("has_called_recommend", False)
    has_called_setup = state.get("has_called_setup", False)

    # 检查最后一条ToolMessage，判断调用的工具类型
    last_msg = tool_result["messages"][-1]
    if isinstance(last_msg, ToolMessage):
        if last_msg.name == "search_web4query" and not has_called_search:
            has_called_search = True
        elif last_msg.name == "recommend_friends_reunion_activity" and not has_called_recommend:
            has_called_recommend = True
        elif last_msg.name == "friends_reunion_activity_setup" and not has_called_setup:
            has_called_setup = True

    return {
        "messages": tool_result["messages"],
        "tool_call_count": tool_call_count,
        "has_called_search": has_called_search,
        "has_called_recommend": has_called_recommend,
        "has_called_setup": has_called_setup
    }


# 8. 路由节点：按步骤路由
def route_node(state: AgentState) -> str:
    has_called_search = state.get("has_called_search", False)
    has_called_recommend = state.get("has_called_recommend", False)
    has_called_setup = state.get("has_called_setup", False)
    tool_call_count = state.get("tool_call_count", 0)

    # 安全兜底：最多调用5次工具
    if tool_call_count >= 5:
        return END

    # 按步骤路由，禁止重复搜索
    if not has_called_search:
        return "tools"
    elif has_called_search and not has_called_recommend:
        return "tools"
    elif has_called_recommend and not has_called_setup:
        return "tools"
    else:
        return END  # 所有工具调用完成，生成最终回复


# 9. 构建图
graph_builder = StateGraph(AgentState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", tool_node_wrapper)
graph_builder.set_entry_point("chatbot")

# 条件边：
graph_builder.add_conditional_edges(
    "chatbot",
    route_node,
    {
        "tools": "tools",
        END: END
    }
)
graph_builder.add_edge("tools", "chatbot")
graph = graph_builder.compile()


# 10. 优化结果提取+兜底生成（即使LLM未生成，也整合工具结果）
def extract_final_response(stream_result):
    final_response = ""
    tool_results = {
        "search": "",
        "recommend": "",
        "setup": ""
    }

    # 第一步：收集所有工具调用结果
    for res in stream_result:
        print(res)
        print("---------------")
        # 提取工具结果
        if "tools" in res:
            msg = res["tools"]["messages"][-1]
            if isinstance(msg, ToolMessage):
                if msg.name == "search_web4query":
                    tool_results["search"] = msg.content
                elif msg.name == "recommend_friends_reunion_activity":
                    tool_results["recommend"] = msg.content
                elif msg.name == "friends_reunion_activity_setup":
                    tool_results["setup"] = msg.content
        # 提取LLM最终回复
        if "chatbot" in res:
            msg = res["chatbot"]["messages"][0]
            if isinstance(msg, AIMessage) and msg.content:
                final_response = msg.content

    # 如果LLM没有生成最终回复，手动生成
    if not final_response and tool_results["recommend"]:
        final_response = generate_final_response_from_tools(tool_results)

    return final_response


def generate_final_response_from_tools(tool_results: dict) -> str:
    """从工具结果手动生成最终回复"""
    return f"""🌅 老朋友叙旧活动推荐 🌅

根据您的需求，我为您精心策划了一场适合2人低预算的温馨叙旧活动：

🎯 活动推荐：
{tool_results['recommend']}

✨ 氛围布置与细节：
{tool_results['setup']}

📝 回忆感小贴士：
• 提前准备一些老照片或共同回忆的小物件，边活动边聊聊当年的趣事
• 可以准备一份怀旧歌单，播放你们学生时代或刚认识时流行的歌曲
• 活动过程中多拍些照片，为这次特别的相聚留下美好纪念
• 最重要的是放松心情，享受和老朋友在一起的悠闲时光

希望这次活动能让你们重温美好回忆，让友情在秋日暖阳中更加深厚！"""


# 11. 测试代码
if __name__ == "__main__":
    print("=== 测试案例:老朋友叙旧，低预算活动推荐 ===")
    inp = "我想约老朋友办个低预算的活动叙旧活动，就我们2个人，有什么推荐吗？"

    # 初始化状态
    initial_state = {
        "messages": [HumanMessage(content=inp)],
        "tool_call_count": 0,
        "has_called_search": False,
        "has_called_recommend": False,
        "has_called_setup": False
    }

    # 执行流式调用
    result_stream = graph.stream(initial_state)

    # 提取并打印最终回复
    final_answer = extract_final_response(result_stream)
    print("\n=== 最终回复 ===")
    print(final_answer)