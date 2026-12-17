import os

import cohere


MODEL = "command-a-plus-05-2026"

def main() -> None:
    #api_key = os.getenv("COHERE_API_KEY")
    api_key = "75wRwfZATAeqGNKv4OBkqHFic64rfcXuvRCqLXjU"
    if not api_key:
        raise SystemExit("Set the COHERE_API_KEY environment variable before starting the chatbot.")

    client = cohere.ClientV2(api_key=api_key)
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer the user's questions clearly.",
        }
    ]

    print("Cohere chatbot ready. Enter 'quit' or 'exit' to stop.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            return
        if not question:
            continue

        messages.append({"role": "user", "content": question})
        response = client.chat(
            model=MODEL,
            messages=messages,
            temperature=0.6,
        )
        answer = "\n".join(
            part.text
            for part in response.message.content
            if getattr(part, "type", None) == "text"
        )
        print(f"Bot: {answer}\n")
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
