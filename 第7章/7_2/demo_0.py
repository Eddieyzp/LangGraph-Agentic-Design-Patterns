
from agent_moudles import web_searach_tool
import datetime
#预定义的搜索工具
search_web4query = web_searach_tool.search_web4query

from langchain.agents import create_agent
import bigmodel
agent = create_agent(
    model=bigmodel.llm,
    system_prompt=f"你是一个智能体，可以使用工具完成任务，现在处理发来的信息内容。在需要的时候可以使用工具，在获得答案时需要对信息进行进一步处理。今天的日期是{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    tools=[search_web4query]
)

result = agent.invoke({"messages":"上海天气怎么样，有什么生活建议吗？"})
result = result["messages"][-1].content
print(result)