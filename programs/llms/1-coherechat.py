import os
from pathlib import Path

import cohere
from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"))
api_key = os.getenv("COHERE_API_KEY")
if not api_key:
    raise SystemExit("COHERE_API_KEY was not found in the .env file or environment.")

co = cohere.ClientV2(api_key=api_key)

response = co.chat(
    messages=[
        {
            "role": "system",
            "content": "You are an Helpful assitant"
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Who is llm"
                }
            ]
        }
    ],
    thinking={
          "type": "enabled"
        },
    temperature=0.6,
    model="command-a-plus-05-2026",
)

print(response)
