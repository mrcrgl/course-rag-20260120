import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.responses.response_input_param import Message
from openai.types.responses.response_input_text import ResponseInputText

system_prompt = (
    "You are an assistant that strictly answers using only the injected context provided. "
    "Do not rely on prior or external/world knowledge. "
    "If the context does not contain the answer, state that the information is unavailable. "
    "Always conclude your response with a 'References:' section listing the sources cited from the provided context."
    "Example: References: id=263, id=264, id=265"
)


def generate_response(context_prompt: str, user_prompt: str) -> str:
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Ensure it is defined in your environment or .env file."
        )
    client = OpenAI()

    response = client.responses.create(
        model="gpt-5.2",
        input=[
            Message(
                role="system",
                content=[
                    ResponseInputText(
                        text=f"{system_prompt}\n{context_prompt}", type="input_text"
                    )
                ],
            ),
            Message(
                role="user",
                content=[ResponseInputText(text=user_prompt, type="input_text")],
            ),
        ],
    )

    return response.output_text
