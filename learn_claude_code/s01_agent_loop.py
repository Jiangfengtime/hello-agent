import os
import subprocess

from anthropic import Anthropic
from anthropic.types import ToolParam
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_URL = os.getenv("ANTHROPIC_BASE_URL")
API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = os.getenv("ANTHROPIC_MODEL")

client = Anthropic(base_url=BASE_URL, auth_token=API_KEY)

SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

TOOLS: list[ToolParam] = [
    {
        "name": "bash",
        "description": "Run a shell command.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
            },
            "required": ["command"]
        }
    }
]

def run_bash(command: str) -> str:
    # 危险操作
    dangerous = ['rm -rf /', 'sudo', 'shutdown', 'reboot', ' > /dev/']
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked."

    try:
        r = subprocess.run(
            command,  # 要执行的命令字符串
            shell=True,  # 交给系统 Shell 解释执行
            cwd=os.getcwd(),  # 在当前 Python 进程的工作目录中执行
            capture_output=True,  # 捕获标准输出 stdout 和错误输出 stderr
            text=True,  # 将捕获的输出解码成字符串，而不是 bytes
            errors="replace",  # 解码遇到非法字符时用替代字符处理，避免解码异常
            timeout=120  # 等待超过 120 秒时，终止子进程并抛出超时异常
        )
        # r.stdout      # 标准输出
        # r.stderr      # 错误输出
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"

def agent_loop(messages: list):
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages, tools=TOOLS, max_tokens=8000
        )

        messages.append({
            "role": "assistant",
            "content": response.content
        })

        if response.stop_reason != 'tool_use':
            return

        results = []
        for tool_block in response.content:
            if tool_block.type == 'tool_use':
                output = run_bash(str(tool_block.input['command']))
                print(output[:200])
                results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_block.id,
                    "content": output
                })
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s01: Agent Loop")
    print("Enter a question, press Enter to send. Type q/quit/exit to quit.")

    history = []
    while True:
        try:
            query = input("请输入您的问题>>")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ('q', 'quit', 'exit'):
            break

        history.append({"role": "user", "content": query})
        agent_loop(history)
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, 'text'):
                    print(block.text)

        print()


