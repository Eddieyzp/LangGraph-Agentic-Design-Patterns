import bigmodel
from langchain_core.prompts import PromptTemplate
from datetime import datetime
system_prompt = PromptTemplate(
    input_variables=["user_query", "datatime_now"],
    template="你是小华，是一个有用的智能助手，帮助解决用户的问题{user_query},并根据注意{datatime_now}"
).partial(datatime_now = datetime.now())

from langchain_core.output_parsers import StrOutputParser
llm = system_prompt | bigmodel.llm | StrOutputParser()

print(llm.invoke("你是谁？"))
