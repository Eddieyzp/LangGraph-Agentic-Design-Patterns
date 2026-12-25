from agent_moudles import web_searach_tool
import datetime
#预定义的搜索工具
search_web4query = web_searach_tool.search_web4query

from langchain.tools import tool
#新增工具1：朋友叙旧类活动推荐（适配好天气、增进友情回忆）
@tool
def recommend_friends_reunion_activity(
    people_count: int,
    budget: str,  # 低/中/高
    activity_style: str,  # 轻松休闲/温馨走心/互动趣味
    weather_type: str  # 晴天/多云/微风（好天气类型）
) -> str:
    """
    推荐适合朋友叙旧的户外/半户外活动（适配好天气），参数说明：
    - people_count: 参与人数（如2人/3-5人/5人以上）
    - budget: 预算等级（低/中/高）
    - activity_style: 活动风格（轻松休闲/温馨走心/互动趣味）
    - weather_type: 好天气类型（晴天/多云/微风）
    """
    # 模拟叙旧活动推荐逻辑（贴合回忆、轻松的核心）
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


#新增工具2：叙旧活动氛围布置/细节建议（提升回忆感）
@tool
def friends_reunion_activity_setup(activity_name: str) -> str:
    """
    根据推荐的叙旧活动，提供氛围布置/细节建议，参数说明：
    - activity_name: 活动名称（如户外野餐/城市骑行/露营烧烤）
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

# 优化系统提示词：聚焦朋友叙旧核心
system_prompt = f"""
你是专业的「朋友叙旧活动策划」智能体，核心目标是推荐适配好天气、能唤醒友情回忆的活动，工具调用规则如下：
1. 若需要实时信息（如当地近期天气、热门叙旧场地、怀旧活动创意），调用search_web4query工具；
2. 若用户明确/隐含人数/预算/风格/天气，先调用recommend_friends_reunion_activity推荐核心活动；
3. 基于推荐的活动，调用friends_reunion_activity_setup补充氛围布置/细节建议；
4. 最终回答需整合所有工具结果，给出完整、可落地的活动方案，语言温暖、有怀旧感，避免生硬。

当前日期：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

from langchain.agents import create_agent
import bigmodel
agent = create_agent(
    model=bigmodel.llm,
    system_prompt=system_prompt,
    tools=[search_web4query, recommend_friends_reunion_activity, friends_reunion_activity_setup]
)


print("=== 测试案例:老朋友叙旧，低预算活动推荐 ===")
result1 = agent.stream({"messages":"我想约老朋友办个低预算的活动叙旧，就我们两个人，有什么推荐吗？"})
# 初始化变量收集最终文本
final_content = []
for chunk in result1:
    # 提取工具返回的文本内容
    if "tools" in chunk:
        tool_msg = chunk["tools"]["messages"][0]
        final_content.append(tool_msg.content)
    # 若有最终模型总结的文本（部分场景会有），也提取
    elif "model" in chunk:
        model_msg = chunk["model"]["messages"][0]
        if model_msg.content and model_msg.content.strip():  # 过滤空内容
            final_content.append(model_msg.content)
# 拼接并打印纯文本内容
print("\n".join(final_content))


