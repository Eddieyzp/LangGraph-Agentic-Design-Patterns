ad_long_term_memory = {
    "client_profile": {  # 客户核心信息（跨项目复用）
        "client_id": "client_007",
        "brand_name": "绿驰新能源汽车",
        "brand_tone": "科技感+生活化",  # 固定风格要求
        "taboo_words": ["最", "第一", "绝对", "根治"],  # 禁用词（合规要求）
        "historical_cases": [
            {"case_id": "case_202410", "type": "国庆海报文案", "summary": "突出续航500km+家庭场景，用‘周末跨省游无焦虑’话术"},
            {"case_id": "case_202501", "type": "春节短视频文案", "summary": "结合‘团圆’主题，强调智能驾驶辅助长途安全"}
        ]
    },
    "industry_rules": {  # 行业通用规则（跨客户复用）
        "new_energy_car": ["需标注续航测试标准（如NEDC/CLTC）", "不得宣传‘零辐射’（无科学依据）", "充电时间需注明‘理想条件下’"],
        "home_appliance": ["节能等级需对应国家能效标识", "噪音值需标注测试环境"]
    }
}

# 短期记忆：当前广告项目信息（项目周期内有效，存储于缓存）
ad_short_term_memory = {
    "current_project": {
        "project_id": "proj_0012",
        "task_type": "绿驰2026款SUV朋友圈广告文案",  # 当前任务
        "client_requirements": [
            "突出CLTC续航1200km",
            "强调L4+级智能驾驶（高速自动跟车、车道保持）",
            "目标人群：30-40岁中产家庭（关注性价比与安全性）",
            "需包含行动指令（如‘点击预约试驾’）"
        ],
        "progress": {"卖点梳理": "已完成", "文案草稿": "待生成3版", "合规检查": "未开始"},
        "temp_materials": ["已提供车型图：白色车身+家庭露营场景图", "slogan备选：‘智驾随行，续航无忧’"]
    }
}

# 状态对象：实时创作进度（当前会话有效）
ad_session_state = {
    "current_step": "生成文案草稿",
    "used_cases": ["case_202510（续航话术参考）"],  # 已复用的历史案例
    "pending_check": ["需确认‘L4+’是否符合行业表述规范"],  # 待解决问题
    "draft_version": 0  # 当前草稿版本
}

# 广告专属知识库：存储文案模板、合规规则、行业案例（实际应用中为向量数据库）
ad_knowledge_base = {
    "new_energy_car_copy_template": "【朋友圈广告文案模板】\n1. 场景切入：‘周末带娃跨省游，不用焦虑充电’\n2. 核心卖点：‘CLTC续航1200km，高速往返无压力’\n3. 差异化：‘L4+智能驾驶，长途开车不腰酸’\n4. 行动指令：‘点击预约试驾，享首年免费基础保养’",
    "wechat_ad_style_guide": "朋友圈广告文案建议：1. 短句为主（每句15字内）；2. 加入场景化词汇（如‘周末’‘家庭’‘通勤’）；3. 行动指令清晰（避免模糊‘了解更多’）",
    "new_energy_compliance": "新能源汽车广告合规要点：1. 续航需标注‘CLTC/NEDC’测试标准；2. 智能驾驶需注明‘辅助驾驶，需人工监控’；3. 不得承诺‘终身免费充电’（需附限制条件）",
    "family_car_copy_case": "家庭SUV文案案例：‘一家五口露营行，后备箱装下帐篷+玩具，续航够往返，孩子睡一路，爸妈不费神’"
}


import requests
import json
from typing import List, Optional, Union, Any,Dict,Tuple
from asyncio import sleep
import os
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI, OpenAIError
import numpy as np

class Qwen3Encoder:
    """基于阿里云百炼服务的Qwen3嵌入编码器（修复批量大小限制）"""

    def __init__(
            self,
            api_key: Optional[str] = None,
            base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
            model: str = "text-embedding-v4",
            dimensions: int = 2048,
            max_retries: int = 3,
            encoding_format: str = "float",
            batch_size: int = 100  # 新增：API 允许的最大批量大小
    ):
        self.api_key = api_key or os.getenv("QWEN_API_KEY")
        if not self.api_key:
            raise ValueError("Qwen3 API密钥不能为空，请提供api_key参数或设置QWEN_API_KEY环境变量")

        self.base_url = base_url
        self.model = model
        self.dimensions = dimensions
        self.max_retries = max_retries
        self.encoding_format = encoding_format
        self.batch_size = batch_size  # 保存批量大小限制

        # 初始化客户端
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        try:
            from openai import AsyncOpenAI
            self.async_client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        except ImportError:
            self.async_client = None
            print("警告：未找到AsyncOpenAI，异步方法将不可用")

    def _prepare_input(self, texts: Union[str, List[str]]) -> List[str]:
        if isinstance(texts, str):
            return [texts]
        elif isinstance(texts, list) and all(isinstance(t, str) for t in texts):
            return texts
        else:
            raise ValueError("输入必须是字符串或字符串列表")

    def _split_into_batches(self, texts: List[str]) -> List[List[str]]:
        """新增：将文本列表按批量大小拆分为多个子列表"""
        return [
            texts[i:i + self.batch_size]
            for i in range(0, len(texts), self.batch_size)
        ]

    def encode(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """同步获取文本嵌入向量（支持大批量，自动拆分）"""
        input_texts = self._prepare_input(texts)
        batches = self._split_into_batches(input_texts)  # 拆分批量
        all_embeddings = []

        for batch in batches:
            for retry in range(self.max_retries + 1):
                try:
                    response = self.client.embeddings.create(
                        model=self.model,
                        input=batch,  # 传入单批文本（≤10条）
                        dimensions=self.dimensions,
                        encoding_format=self.encoding_format
                    )
                    batch_embeddings = [item.embedding for item in response.data]
                    all_embeddings.extend(batch_embeddings)  # 合并批次结果
                    break  # 批次成功，跳出重试循环

                except OpenAIError as e:
                    if retry >= self.max_retries:
                        raise RuntimeError(
                            f"Qwen3嵌入API调用失败（批次大小：{len(batch)}），已达到最大重试次数({self.max_retries})"
                        ) from e
                    wait_time = 2 ** retry
                    print(f"Qwen3嵌入API调用失败，将在{wait_time}秒后重试（{retry + 1}/{self.max_retries}）: {str(e)}")
                    sleep(wait_time)
                except Exception as e:
                    raise RuntimeError(f"获取嵌入向量时发生意外错误: {str(e)}") from e

        return all_embeddings

    async def aencode(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """异步获取文本嵌入向量（支持大批量，自动拆分）"""
        if not self.async_client:
            raise RuntimeError("异步客户端未初始化，请检查是否安装了支持异步的openai版本")

        input_texts = self._prepare_input(texts)
        batches = self._split_into_batches(input_texts)  # 拆分批量
        all_embeddings = []

        for batch in batches:
            for retry in range(self.max_retries + 1):
                try:
                    response = await self.async_client.embeddings.create(
                        model=self.model,
                        input=batch,  # 传入单批文本（≤10条）
                        dimensions=self.dimensions,
                        encoding_format=self.encoding_format
                    )
                    batch_embeddings = [item.embedding for item in response.data]
                    all_embeddings.extend(batch_embeddings)  # 合并批次结果
                    break  # 批次成功，跳出重试循环

                except OpenAIError as e:
                    if retry >= self.max_retries:
                        raise RuntimeError(
                            f"Qwen3嵌入API异步调用失败（批次大小：{len(batch)}），已达到最大重试次数({self.max_retries})"
                        ) from e
                    wait_time = 2 ** retry
                    print(f"Qwen3嵌入API异步调用失败，将在{wait_time}秒后重试（{retry + 1}/{self.max_retries}）: {str(e)}")
                    await sleep(wait_time)
                except Exception as e:
                    raise RuntimeError(f"异步获取嵌入向量时发生意外错误: {str(e)}") from e

        return all_embeddings

def semantic_search(
        query: str,
        documents: Any,  # 支持嵌套字典、列表等复杂结构（如客户档案、行业规则等）
        model: Any = None,  # 嵌入模型实例，默认使用Qwen3Encoder
        top_k: int = 2  # 返回最相关的文档数量
) -> List[str]:
    """
    广告场景专用语义搜索函数：从文档中检索与文案需求最相关的内容（如模板、规则、案例）

    参数：
        query：用户的文案需求描述（例如"新能源汽车朋友圈文案，突出续航和智能驾驶"）
        documents：待检索的广告相关文档（支持嵌套字典、列表等复杂结构，如客户档案、行业规范）
        model：用于生成文本嵌入向量的模型实例（默认自动初始化Qwen3Encoder）
        top_k：需要返回的最相关文档数量（默认返回前2条）

    返回：
        列表：包含前top_k条高相关度的文档内容（已转换为可读文本格式）
    """
    # 初始化嵌入模型：若未传入模型，默认使用阿里云百炼的Qwen3模型（适配中文广告文案语义）
    if model is None:
        model = Qwen3Encoder(
            api_key="sk-17f687f6c5ac4647a9d9f649598a7cfe",  # 阿里云百炼API密钥
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",  # 兼容OpenAI格式的API地址
            model="text-embedding-v4",  # 指定Qwen3的文本嵌入模型版本
            dimensions=2048  # 嵌入向量维度（2048维适配广告场景的细粒度语义）
        )

    # 边界处理：若文档为空，直接返回空列表（避免后续无意义计算）
    if not documents:
        return []

    # 辅助函数：将嵌套数据结构（字典/列表）转换为带层级的可读文本
    # 作用：保留原始数据的层级关系，确保嵌入向量能准确反映文档语义
    def convert_to_text(data, indent=0) -> str:
        """
        递归转换嵌套结构为文本

        参数：
            data：待转换的数据（可为字典、列表、字符串等任意类型）
            indent：缩进空格数（控制文本层级，初始为0）

        返回：
            字符串：带缩进的结构化文本（保留原始数据的层级关系）
        """
        text_parts = []  # 存储文本片段的列表，最终拼接为完整文本
        if isinstance(data, dict):

            # 处理字典：遍历键值对，键名+缩进+递归处理值
            for key, value in data.items():
                text_parts.append(f"{'  ' * indent}{key}: {convert_to_text(value, indent + 1)}")
        elif isinstance(data, list):
            # 处理列表：遍历元素，按序号+缩进+递归处理元素
            for i, item in enumerate(data):
                text_parts.append(f"{'  ' * indent}第{i + 1}项: {convert_to_text(item, indent + 1)}")
        else:
            # 处理基础类型（字符串/数字等）：直接转换为字符串+缩进
            text_parts.append(f"{'  ' * indent}{str(data)}")
        return '\n'.join(text_parts)  # 拼接所有片段为完整文本

    # 提取文档文本列表：根据输入文档的类型（字典/列表/其他）进行转换
    # 目的：将复杂结构统一转为文本列表，便于后续生成嵌入向量

    if isinstance(documents, dict):
        # 若文档是字典（如ad_long_term_memory），取每个value转换为文本
        doc_texts = [convert_to_text(doc) for doc in documents.values()]

    elif isinstance(documents, list):
        # 若文档是列表（如多个案例集合），直接转换每个元素为文本
        doc_texts = [convert_to_text(item) for item in documents]
    else:
        # 其他类型（如单个字符串/对象），直接转换为文本
        doc_texts = [convert_to_text(documents)]

    # 生成嵌入向量：将文本转为数值向量（语义的数学表示）
    query_embedding = model.encode(query)[0]  # 生成查询文本的嵌入向量（取第一个结果）
    doc_embeddings = model.encode(doc_texts)  # 生成所有文档文本的嵌入向量

    # 计算语义相似度：用余弦相似度衡量查询与文档的相关度
    # 余弦相似度越接近1，说明语义越相似；越接近0，说明越不相关
    similarities = cosine_similarity(
        np.array(query_embedding).reshape(1, -1),  # 调整查询向量形状（1行n列）
        np.array(doc_embeddings)  # 文档向量矩阵（m行n列，m为文档数量）
    )[0]  # 取结果的第一行（查询与每个文档的相似度）

    # 排序并筛选结果：按相似度降序排列，取前top_k条高相关度文档
    sorted_indices = np.argsort(similarities)[::-1]  # 获取降序排列的索引

    # 过滤低相关度结果：仅保留相似度>0.3的文档（广告场景经验阈值，避免无关内容）
    retrieved_docs = []
    for i in sorted_indices[:top_k]:  # 取前top_k个索引
        if similarities[i] > 0.3:  # 过滤低相似度文档
            retrieved_docs.append(doc_texts[i])  # 添加原始文本到结果列表

    return retrieved_docs  # 返回筛选后的高相关度文档

# 广告场景专用读取函数：整合记忆与知识库
def read_ad_context(user_query: str, long_memory: dict, short_memory: dict, session_state: dict) -> str:
    """
    读取广告文案创作所需上下文：客户风格+需求+合规+案例
    """
    retrieved_context = []

    # 1. 读取客户长期记忆（品牌风格+禁用词）
    client_profile = long_memory["client_profile"]
    retrieved_context.append(
        f"品牌要求：风格={client_profile['brand_tone']}，禁用词={','.join(client_profile['taboo_words'])}")
    # 追加历史案例（相关性匹配）
    for case in client_profile["historical_cases"]:
        if "续航" in case["summary"] or "智能驾驶" in case["summary"]:
            retrieved_context.append(f"历史参考案例：{case['type']} - {case['summary']}")

    # 2. 读取当前项目短期记忆（客户需求+进度）
    current_proj = short_memory["current_project"]
    retrieved_context.append(
        f"当前任务：{current_proj['task_type']}，客户需求：{';'.join(current_proj['client_requirements'])}")
    retrieved_context.append(f"项目进度：{current_proj['progress']}，可用素材：{current_proj['temp_materials']}")

    # 3. 语义搜索知识库（模板+合规+案例）
    search_query = f"{user_query}，目标平台=朋友圈，行业=新能源汽车"
    relevant_docs = semantic_search(search_query, ad_knowledge_base, top_k=2)
    retrieved_context.extend(relevant_docs)

    # 4. 读取会话状态（待解决问题）
    if session_state["pending_check"]:
        retrieved_context.append(f"待确认问题：{','.join(session_state['pending_check'])}")

    # 去重并整合为字符串（适配AI文案模型输入）
    return "\n\n".join(list(set(retrieved_context)))

# -------------------------- 1. 定义角色专属输出模型（结构化输出，便于后续使用）--------------------------
from pydantic import BaseModel,Field
class CopywriterOutput(BaseModel):
    """文案师输出模型：3版差异化朋友圈广告文案"""
    version_1: str = Field(description="场景化突出版：侧重家庭使用场景，短句为主")
    version_2: str = Field(description="卖点聚焦版：强化续航+智能驾驶核心优势")
    version_3: str = Field(description="活动引流版：结合行动指令，促进预约试驾")

class ComplianceOutput(BaseModel):
    """合规师输出模型：结构化合规检查结果"""
    forbidden_words_check: str = Field(description="禁用词检查结果：无违规/存在违规（列出具体词汇）")
    industry_compliance_check: str = Field(description="行业合规检查：无违规/存在违规（列出具体问题）")
    revised_suggestion: str = Field(description="修正建议：针对违规点的优化方案")

class DesignerOutput(BaseModel):
    """设计师输出模型：视觉需求清单"""
    core_visual_elements: List[str] = Field(description="核心视觉元素：如车型（白色车身）、家庭场景（露营/跨省游）")
    style_requirement: str = Field(description="风格要求：结合品牌调性（科技感+生活化），适配朋友圈视觉")
    layout_suggestion: str = Field(description="版式建议：如文案位置、图片搭配逻辑")
    material_usage: str = Field(description="素材使用：明确可用素材（如车型图+家庭露营图）的应用方式")

from pydantic import BaseModel,Field
class EntityPoint(BaseModel):
    """实体提取：强制保留广告核心要素（避免关键信息丢失）"""
    brand:str = Field(default="",description="提取品牌名。")
    selling_points:List = Field(default=[],description="提取核心卖点,一般不超过3个。")
    compliance:str = Field(default="",description="禁用绝对化用语,例如：最,第一,绝对。")

# -------------------------- 2. 多角色Agent生成函数（统一入口，按角色隔离上下文）--------------------------
from langchain.agents import create_agent
import bigmodel
global global_shared_state
global_shared_state = {}
def generate_role_agent(role: str, initial_context: str, extract_key_context: str, user_query: str):
    """
    生成角色专属Agent：根据角色筛选上下文，配置专属Prompt
    role: 角色类型（copywriter=文案师, compliance=合规师, designer=设计师）
    initial_context: 原始整合上下文
    extract_key_context: 核心信息摘要（品牌+卖点+合规）
    user_query: 用户核心需求
    """
    # 角色专属上下文筛选（只保留与角色相关的信息，避免干扰）
    def filter_context_by_role(role: str, context: str) -> str:
        role_keywords = {
            "copywriter": ["品牌要求", "历史参考案例", "客户需求", "朋友圈广告文案模板", "家庭SUV文案案例", "行动指令"],
            "compliance": ["禁用词", "合规要点", "行业规则", "待确认问题", "核心卖点"],
            "designer": ["品牌调性", "可用素材", "场景切入", "目标人群", "视觉元素"]
        }
        # 筛选包含角色关键词的上下文段落
        filtered_lines = [line for line in context.split("\n\n") if any(kw in line for kw in role_keywords[role])]
        return "\n\n".join(filtered_lines) if filtered_lines else context

    # 筛选角色专属上下文
    role_context = filter_context_by_role(role, initial_context)

    # -------------------------- 角色专属System Prompt --------------------------
    if role == "copywriter":
        system_prompt = f"""
        你是资深朋友圈广告文案师，专注新能源汽车家庭用户场景创作，需满足以下要求：
        1. 核心依据：
           - 专属信息：{role_context}
           - 核心要素：{extract_key_context}
           - 用户需求：{user_query}（30-40岁家庭用户，关注续航+智能驾驶+实用性）
           - 全局共享状态 {global_shared_state} (全局共享状态：存储跨角色传递的中间结果)
        2. 创作规则：
           - 风格：品牌调性=科技感+生活化，短句为主（每句≤15字），无口语化冗余
           - 合规：严格避开禁用词，续航标CLTC，智能驾驶注明"辅助驾驶需人工监控"
           - 差异化：3版文案侧重不同（场景/卖点/引流），均包含清晰行动指令
        3. 输出要求：严格遵循CopywriterOutput模型格式，仅输出JSON结构，无额外解释
        """
        response_format = CopywriterOutput

    elif role == "compliance":
        system_prompt = f"""
        你是新能源汽车广告合规审核专家，负责全面检查文案合规性，需满足以下要求：
        1. 审核依据：
           - 专属信息：{role_context}（重点关注禁用词、行业合规规则）
           - 核心要素：{extract_key_context}（核对卖点表述合规性）
           - 全局共享状态 {global_shared_state} (全局共享状态：存储跨角色传递的中间结果)
        2. 审核范围：
           - 禁用词：检查是否包含"最""第一""绝对"等禁忌词汇
           - 行业合规：续航是否标CLTC、智能驾驶是否注明辅助属性、无虚假承诺
        3. 输出要求：严格遵循ComplianceOutput模型格式，仅输出JSON结构，无额外解释
        """
        response_format = ComplianceOutput

    elif role == "designer":
        system_prompt = f"""
        你是朋友圈广告视觉设计师，需提取精准视觉需求，适配家庭用户审美，要求如下：
        1. 需求依据：
           - 专属信息：{role_context}（重点关注可用素材、场景关键词、品牌调性）
           - 核心要素：{extract_key_context}（卖点可视化：续航→长途场景，智能驾驶→轻松驾驶场景）
           - 全局共享状态 {global_shared_state} (全局共享状态：存储跨角色传递的中间结果)
           - 用户需求：30-40岁家庭用户（偏好温馨、实用、有质感的视觉风格）
        2. 输出要求：严格遵循DesignerOutput模型格式，仅输出JSON结构，无额外解释
        """
        response_format = DesignerOutput

    else:
        raise ValueError(f"不支持的角色：{role}，可选角色：copywriter/compliance/designer")

    # 生成角色专属Agent
    role_agent = create_agent(
        model=bigmodel.llm,
        system_prompt=system_prompt,
        response_format=response_format  # 绑定结构化输出模型
    )
    return role_agent

# 3. 执行各角色任务（传入空messages，因上下文已嵌入system_prompt；若需多轮对话可补充历史消息）
def run_agent(agent, role_name: str):
    try:
        reply = agent.invoke({"messages": []})
        result = reply["structured_response"]
        print(f"\n【{role_name}输出结果】")
        global_shared_state[role_name] = result
        print("-" * 50)
        # if isinstance(result, (CopywriterOutput, ComplianceOutput, DesignerOutput)):
        #     print(result)
        return result
    except Exception as e:
        print(f"\n【{role_name}执行失败】：{str(e)}")
        return None

def extract_key_point(full_context: str) -> str:
    """压缩广告上下文：提取核心要素（品牌+卖点+合规+行动指令），解决乱码和格式问题"""
    # 配置JSON输出解析器（强制Agent按Pydantic模型输出）

    # 优化System Prompt：明确格式要求+提取重点
    system_prompt = f"""
    你是广告上下文提取专家，需从以下文本中提取3类核心信息：
    1. brand：仅提取品牌名（如绿驰新能源汽车）
    2. selling_points：提取不超过3个核心卖点，需包含测试标准/功能细节（如CLTC续航600km、L2+级智能驾驶）
    3. compliance：仅列禁用词或合规标注要求（如禁用'最'/'第一'，续航需标CLTC）

    输出要求：
    - 严格遵循以下JSON格式（字段不可增减）：
    {{
        class EntityPoint(BaseModel):
            实体提取：强制保留广告核心要素（避免关键信息丢失）
            brand:str = Field(default="",description="提取品牌名。")
            selling_points:List = Field(default=[],description="提取核心卖点,一般不超过3个。")
            compliance:str = Field(default="",description="禁用绝对化用语,例如：最,第一,绝对。")
    }}
    - 中文直接输出，不使用Unicode转义
    - 内容精简，无冗余描述
    """

    # 初始化Agent（绑定解析器+明确输出格式）
    extract_agent = create_agent(
        model=bigmodel.llm,
        system_prompt=system_prompt,
        response_format=EntityPoint
    )

    # 调用Agent提取信息（输入格式标准化）
    try:
        reply = extract_agent.invoke({"messages": full_context})
        # 解析得到的是EntityPoint实例，而非字典
        extracted_info = reply["structured_response"]

        # 4. 压缩为自然文本（改用对象.属性方式访问）
        compressed_text = (
            f"品牌：{extracted_info.brand} | "  # 改为 .brand
            f"核心卖点：{';'.join(extracted_info.selling_points)} | "  # 改为 .selling_points
            f"合规要求：{extracted_info.compliance} | "  # 改为 .compliance
            f"行动指令：点击预约试驾"
        )
        return compressed_text

    except Exception as e:
        print(f"提取失败：{str(e)}")
        # 降级方案保持不变
        fallback_text = "品牌：绿驰新能源汽车 | 核心卖点：CLTC续航600km；L2+级智能驾驶（高速自动跟车/车道保持） | 合规要求：禁用最/第一/绝对；续航标CLTC；智能驾驶需注人工监控 | 行动指令：点击预约试驾"
        return fallback_text

def compress_text(ad_context: str,extract_key_context:str,user_query:str,max_token = 6000) -> str:
    # 优化System Prompt：明确格式要求+提取重点

    system_prompt = f"""
    你是资深广告文案压缩专家，需基于以下信息生成精准、简洁的压缩广告上下文：

    1. 基础素材：
       - 广告全文：{ad_context}（作为信息来源基础，优先保留其中与核心卖点强相关的细节）
       - 提取的重点信息：{extract_key_context}（这是核心骨架，需完整覆盖其中的关键要素，如品牌、核心卖点、合规信息等）
       - 用户需求：{user_query}（需针对性突出用户可能关注的内容，例如用户问"续航"则优先强化续航相关信息）

    2. 压缩目标：
       - 核心任务：提炼广告「核心上下文」—— 即能完整说明"是什么产品、有什么核心价值、为何适合用户"的关键信息。
       - 优先级排序：先保证 extract_key_context 中的关键要素不遗漏，再结合 user_query 调整信息权重，最后从 ad_context 补充必要细节（避免冗余）。

    3. 格式与约束：
       - 语言：自然流畅，无重复表述，避免口语化冗余词汇（如"非常""极其"等）。
       - 长度：严格控制在 {max_token}  tokens 以内，确保信息紧凑。
       - 禁忌：不编造未提及的信息，不违背 extract_key_context 中的合规要求（如有）。

    请直接输出压缩后的广告上下文文本，无需额外解释。
    """

    compress_agent = create_agent(
        model=bigmodel.llm,
        system_prompt=system_prompt,)
    reply = compress_agent.invoke({"messages": ""})
    compressed_content = (reply["messages"][-1].content)
    return compressed_content



if __name__ == '__main__':

    user_query = "绿驰2026款SUV朋友圈广告文案，突出CLTC续航1200km和L4+智能驾驶，目标30-40岁家庭用户"
    #输出创作所需上下文（供AI文案模型使用）
    print("广告文案创作上下文：")
    print("="*50)
    ad_context = read_ad_context(user_query,long_memory=ad_long_term_memory,short_memory=ad_short_term_memory,session_state=ad_session_state)

    extract_key_context = extract_key_point(ad_context)

    print("-" * 100)
    compressed_content = compress_text(ad_context=ad_context, extract_key_context=extract_key_context,
                                       user_query=user_query)
    print(compressed_content)

    # 2. 生成三大角色Agent
    copywriter_agent = generate_role_agent("copywriter", compressed_content, extract_key_context, user_query)
    compliance_agent = generate_role_agent("compliance", compressed_content, extract_key_context, user_query)
    designer_agent = generate_role_agent("designer", compressed_content, extract_key_context, user_query)

    # 执行并输出结果
    copywriter_result = run_agent(copywriter_agent, "文案师")
    compliance_result = run_agent(compliance_agent, "合规师")
    designer_result = run_agent(designer_agent, "设计师")

    # 打印最终共享状态（查看上下文传递结果）
    print("\n=== 最终全局共享状态 ===")
    for key in global_shared_state:
        print(key)
        print(global_shared_state[key])
        print("--------------------------------------------------")



