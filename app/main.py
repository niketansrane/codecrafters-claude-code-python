import argparse
import os
import sys
import json

from openai import OpenAI
from openai.types.chat import ChatCompletion

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "user", "content": args.p}]

    reply: ChatCompletion = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=messages,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read and return the contents of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "The path to the file to read",
                            }
                        },
                        "required": ["file_path"],
                    },
                },
            }
        ],
    )

    if not reply.choices or len(reply.choices) == 0:
        raise RuntimeError("no choices in response")

    reply_message = reply.choices[0].message
    # print(reply_message)
    while reply_message.tool_calls:
        messages.append(reply_message)
        for tool in reply_message.tool_calls:
            function = tool.function
            if function.name.lower() == "read":
                args = json.loads(function.arguments)
                with open(args["file_path"], encoding="utf-8") as file:
                    result = file.read()
                messages.append(
                    {"role": "tool", "tool_call_id": tool.id, "content": result}
                )
        reply: ChatCompletion = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "description": "Read and return the contents of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to read",
                                }
                            },
                            "required": ["file_path"],
                        },
                    },
                }
            ],
        )

        reply_message = reply.choices[0].message
    print(reply_message.content)

    # if reply_message.tool_calls:
    #     first_tool_call = reply_message.tool_calls[0]
    #     function = first_tool_call.function
    #     if function.name.lower() == "read":
    #         args = json.loads(function.arguments)
    #         with open(args["file_path"], encoding="utf-8") as file:
    #             print(file.read())
    # else:
    #     print(reply_message.content)


if __name__ == "__main__":
    main()
