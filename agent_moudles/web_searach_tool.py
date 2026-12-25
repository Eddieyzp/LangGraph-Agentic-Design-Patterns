from langchain_tavily import TavilySearch
# 从langchain_community.document_loaders模块导入WebBaseLoader，用于加载网页内容
from langchain_community.document_loaders import WebBaseLoader
# 从langchain_core.tools模块导入tool装饰器，用于将函数注册为LangChain工具
from langchain_core.tools import tool

def tavily_search(query: str,max_results = 1) -> list:
    """使用Tavily搜索引擎获取查询内容的相关信息。

    利用TavilySearch工具进行网络搜索，返回与查询内容相关的搜索结果，
    最多返回3条结果，包含每条结果的标题、内容摘要和来源URL等信息。

    参数：
        query (str)：需要搜索的查询字符串，例如"桦加沙天气"。

    返回值：
        list：包含搜索结果的列表，每个元素为一个字典，包含以下键：
            - "title"：结果标题
            - "content"：内容摘要
            - "url"：来源网页URL
            - 其他可能的元数据字段
    注意：
        - 需确保Tavily API密钥有效（此处已配置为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，请读者替换成读者自己的API Key）
        - 最大返回结果数固定为3条
        - 搜索结果的相关性和完整性依赖于Tavily搜索引擎

    """
    # 初始化TavilySearch工具，设置API密钥和最大返回结果数
    tavily_tool = TavilySearch(
        max_results=3,
        tavily_api_key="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"  #替换成读者自己的API Key
    )
    # 调用搜索工具并获取结果
    search_results = tavily_tool.invoke(query)
    # 返回结果中的results列表
    return search_results.get("results", [])




def scrape_webpages(urls: list[str]) -> str:
    """使用requests和bs4抓取提供的网页以获取详细信息。

    利用LangChain的WebBaseLoader抓取多个网页内容，该加载器内部使用
    requests库和BeautifulSoup4进行HTML解析。函数会加载每个URL，
    提取页面内容和元数据，然后将结果格式化为结构化的文档块。

    参数：
        urls (list[str])：要抓取的网页URL列表。每个URL都应是有效的
                         HTTP或HTTPS网址。

    返回值：
        str：包含所有抓取文档的格式化字符串。每个文档都用类XML标签包裹，
             格式为：<Document name="标题">页面内容</Document>
             多个文档之间用两个换行符分隔。

    注意：
        - 函数依赖LangChain的WebBaseLoader执行实际的抓取操作
        - 文档标题会从元数据中提取（如果可用）
        - 如果页面无法加载或解析，可能会被排除在结果之外
        - 返回的格式使用类XML的文档标签，便于后续解析
    """
    # 创建WebBaseLoader实例，传入要抓取的URL列表
    loader = WebBaseLoader(urls)
    # 加载所有URL对应的网页内容，返回文档对象列表
    docs = loader.load()
    # 将每个文档对象格式化为类XML字符串，并用两个换行符分隔多个文档
    return "\n\n".join(
        [
            f'<Document name="{doc.metadata.get("title", "")}">\n{doc.page_content}\n</Document>'
            for doc in docs
        ]
    )

@tool
def search_web4query(query: str,max_results = 2) -> str:
    """整合网络搜索与网页抓取能力，获取指定查询词的相关网页详细内容。

    该函数是tavily_search（网络搜索）和scrape_webpages（网页抓取）的上层封装函数，
    先通过Tavily搜索引擎获取与查询词匹配的URL列表（最多3条），再调用网页抓取函数
    解析这些URL的正文内容，最终返回结构化的格式化字符串，实现"搜索-抓取-格式化"一站式能力。

    参数：
        query (str)：需要查询的核心关键词或完整语句，例如"谷歌在人工智能领域的贡献"。

    返回值：
        str：包含所有抓取网页内容的结构化字符串，格式规则如下：
             1. 单个网页内容用<Document>类XML标签包裹，name属性为网页标题（无则为空）；
             2. 标签内部为网页正文内容；
             3. 多个网页内容之间用两个换行符分隔。
             示例：
             <Document name="谷歌AI发展历程">谷歌在Transformer架构...</Document>

             <Document name="">...</Document>

    注意：部分网页可能因反爬机制、权限限制返回空内容，此类内容仍会保留空的<Document>标签。
    """
    results = tavily_search(query=query,max_results = max_results)
    urls = [result["url"] for result in results]

    result_content = scrape_webpages(urls)
    return (result_content)


if __name__ == '__main__':
    query = "谷歌在人工智能领域的贡献"
    result_content = search_web4query.invoke({"query":query})
    print(result_content)