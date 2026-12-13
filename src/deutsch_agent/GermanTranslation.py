from pydantic import BaseModel, Field
from langchain.tools import tool
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI


class GermanTranslation(BaseModel):
    translations: list[str] = Field(description="Natural German translations")
    part_of_speech: str
    gender: str | None = Field(
        default=None,
        description="der, die, or das for German nouns"
    )
    example_sentence: str
    notes: str


translator_model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0,
).with_structured_output(GermanTranslation)


@tool
def translate_to_german(
    english_word: str,
    context: str = "",
) -> str:
    """Translate an English word or phrase into natural German."""

    current_path = Path.cwd()
    with open(f"{current_path}/system_prompt.md", "r", encoding="utf-8") as file:
        system_prompt = file.read()

    prompt = system_prompt

    result = translator_model.invoke(prompt)
    return result.model_dump_json()