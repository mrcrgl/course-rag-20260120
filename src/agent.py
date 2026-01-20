import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.responses.response_input_param import Message
from openai.types.responses.response_input_text import ResponseInputText

system_prompt = (
    "You are an assistant that strictly answers using only the injected context provided. "
    "Do not rely on prior or external/world knowledge. "  # Kein Welt Wissen!
    "If the context does not contain the answer, state that the information is unavailable. "  # Reduziert Haluzination
    "Always conclude your response with a footer section. "
    "Fields:"
    "- `references` is a list of context id's"
    "- `confidence` (0.0-1.0) score the quality of the response based on the question and provided information."
    "- `relevance`  (0.0-1.0) score of how relevant are the provided information to answer the question."
    ""
    "Example Footer section:"
    "---FOOTER BEGIN---"
    "```yaml"
    "references: [123, 534]"
    "confidence: 0.0"
    "relevance: 0.0"
    "```"
    "---FOOTER END---"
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
        input= [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"{system_prompt}\n{context_prompt}",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": user_prompt,
                    }
                ],
            },
        ]
    )

    return response.output_text
