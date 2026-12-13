from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI


MODEL_NAME = "gemini-3.1-flash-lite"


class LearningResult(BaseModel):
    paragraph: str = Field(
        description="A helpful paragraph teaching the requested German expression"
    )


class GermanTranslator:
    def __init__(self):
        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env")

        self.model = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            temperature=0,
        ).with_structured_output(LearningResult)

    def teach(self, request: str) -> str:
        prompt = f"""You are a friendly German tutor. Teach the user based on this request:

{request}

Write one useful paragraph in English, including natural German expressions and
an example sentence. Explain pronunciation or grammar when relevant. Do not return JSON."""

        result = self.model.invoke(prompt)
        return result.paragraph.strip()

    def as_tool(self):
        translator = self

        @tool
        def german_tutor(
            learning_request: str,
        ) -> str:
            """Teach the user German based on their learning request."""
            return translator.teach(learning_request)

        return german_tutor


def init_agent():
    translator = GermanTranslator()
    prompt_path = Path(__file__).resolve().parent / "system_prompt.md"
    with prompt_path.open("r", encoding="utf-8") as file:
        deustch_tutor_prompt = file.read()

    return create_agent(
        model=f"google_genai:{MODEL_NAME}",
        tools=[translator.as_tool()],
        system_prompt=deustch_tutor_prompt,
    )


def main():
    agent = init_agent()
    while True:
        try:
            request = input("What would you like to learn in German? ")
            if request.strip().lower() in {"exit", "quit"}:
                break
            if not request.strip():
                continue
            response = agent.invoke({
                "messages": [{"role": "user", "content": request}]
            })
        except EOFError:
            break
        content = response["messages"][-1].content
        if isinstance(content, list):
            content = "\n".join(
                block.get("text", "") for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        print(f"\n{content}\n")

if __name__ == "__main__":
    main()
