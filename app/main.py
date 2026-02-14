import argparse
import os
import sys
import json
import subprocess

from openai import OpenAI
from openai.types.chat import ChatCompletion

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


TOOLS = [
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
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    }
                },
            },
        },
    },
]
LLM_MODEL = "anthropic/claude-haiku-4.5"


def main() -> None:
    """
    Sample main method
    """
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "user", "content": args.p}]

    while True:
        reply: ChatCompletion = client.chat.completions.create(
            model=LLM_MODEL, messages=messages, tools=TOOLS
        )

        if not reply.choices or len(reply.choices) == 0:
            raise RuntimeError("no choices in response")

        reply_message = reply.choices[0].message
        messages.append(reply_message)
        if not reply_message.tool_calls:
            print(reply_message.content)
            sys.exit(0)
        for tool in reply_message.tool_calls:
            function = tool.function
            if function.name.lower() == "read":
                args = json.loads(function.arguments)
                file_path = args["file_path"]
                with open(file_path, encoding="utf-8") as file:
                    result = file.read()
                messages.append(
                    {"role": "tool", "tool_call_id": tool.id, "content": result}
                )
            elif function.name.lower() == "write":
                args = json.loads(function.arguments)
                file_path = args["file_path"]
                content = args["content"]
                with open(file_path, "w+", encoding="utf-8") as file:
                    file.write(content)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool.id,
                        "content": "File updated successfully with new content.",
                    }
                )
            elif function.name.lower() == "bash":
                args = json.loads(function.arguments)
                command: str = args["command"]
                print(f"Found command from LLM: {command}")
                command_list = command.strip().split(" ")
                result = subprocess.run(command_list, capture_output=True, text=True)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool.id,
                        "content": f"Command returned following output: Output: {result.stdout}, error: {result.stderr}, Return code: (if any): {result.returncode}",
                    }
                )


if __name__ == "__main__":
    main()
