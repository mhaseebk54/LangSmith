from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

os.environ['LANGCHAIN_PROJECT'] = 'Sequential LLM App'

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model = ChatOllama(model='deepseek-v3.1:671b-cloud',temperature=0.7)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config ={
    'run_name': 'sequenntial_chain',
    'tags' : ['llmapp','report_generation','summarization'],
    'metadata' : {'model':'deepseek-v3.1:671b-cloud','model_temperature':'0.7','parser':'strouputparser'}
}

result = chain.invoke({'topic': 'Unemployment in Pakistan'},config=config)

print(result)
