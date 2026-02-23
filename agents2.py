from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langsmith import traceable
import requests
from dotenv import load_dotenv
import os

load_dotenv()


os.environ["LANGCHAIN_TRACING_V2"] = "true"
 # Your project name

@tool
@traceable(name="get_conversion_factor")
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
    This function fetches the currency conversion factor between a given base currency and a target currency
    """
    url = f'https://v6.exchangerate-api.com/v6/c754eab14ffab33112e380ca/pair/{base_currency}/{target_currency}'
    response = requests.get(url)
    return response.json()

@tool
@traceable(name="convert_currency")
def convert(base_currency_value: int, conversion_rate: float) -> float:
    """
    Given a currency conversion rate this function calculates the target currency value from a given base currency value
    """
    return base_currency_value * conversion_rate

@traceable(name="currency_conversion_agent", run_type="chain")
def run_agent(user_query: str):
    llm = ChatOpenAI(model="gpt-4.1")
    llm_with_tools = llm.bind_tools([get_conversion_factor, convert])
    
    messages = [
        SystemMessage(content="You are a helpful assistant and always do proper reasoning based on question."),
        HumanMessage(user_query)
    ]
    
    conversion_rate = None
    
    while True:
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)
        
        if not ai_message.tool_calls:
            break
            
        for tool_call in ai_message.tool_calls:
            tool_map = {
                "get_conversion_factor": get_conversion_factor,
                "convert": convert,
            }
            selected_tool = tool_map[tool_call["name"]]
            print(f"Invoking tool: {tool_call['name']} with args: {tool_call['args']}")
            
            args = tool_call["args"]
            if tool_call["name"] == "convert":
                args["conversion_rate"] = conversion_rate
                
            result = selected_tool.invoke(args)
            
            if tool_call["name"] == "get_conversion_factor":
                conversion_rate = result["conversion_rate"]
                
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )
    
    return messages[-1].content

if __name__ == "__main__":
    result = run_agent("What is the conversion factor between INR and USD, and based on that can you convert 10 inr to usd")
    print(result)
