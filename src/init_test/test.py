from langchain.agents import create_agent
from dotenv import load_dotenv
from pathlib import Path

def get_response(prompt: str) -> str:
    response = agent.invoke({"messages": [prompt]})
    clean_response = response["messages"][-1].text
    
    return clean_response

def init_agent():
    global agent
    global system_prompt

    load_dotenv()

    current_path = Path.cwd()
    # print(f"current path: {current_path}")
    with open(f"{current_path}/system_prompt.md", "r", encoding="utf-8") as file:
        system_prompt = file.read()

    agent = create_agent(
        model="google_genai:gemini-3.1-flash-lite",
        tools=[check_stock],
        system_prompt=system_prompt        
        )

def check_stock(item: str, color: str) -> str:
    """
    Get the current stock details
    """
    print(f"check_stock() called with item={item!r}, color={color!r}")

    fake_stock = {
        ("hoodie", "blue"): 4,
        ("hoodie", "black"): 12,
        ("t-shirt", "blue"): 30,
    }

    if (item.lower(), color.lower()) in fake_stock:
        print(f"We're in stock! Still have {color} {item} left")
    else:
        print(f"We're out of stock... Will let you know when we have {color} {item} ASAP")

def main():
    init_agent()
    while True:
        try:
            prompt = input("Input: ")
            if prompt == "exit": break
            response = get_response(prompt)
        except EOFError:
            break
        print(f'\n{response}')

if __name__ == "__main__":
    main()
