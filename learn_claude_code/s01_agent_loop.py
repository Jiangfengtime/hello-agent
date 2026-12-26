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


ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix"
    "Bash or PowerShell sync"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)


SYSTEM = (f"You are a coding agent at {os.getcwd()}. Environment: {ENVIRONMENT_PROMPT}. "
          "Use bash to solve tasks. Act, don't explain.")

# 模型根据工具名和 input_schema 生成调用参数，真正执行命令的是下面的 run_bash。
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
    # any 在第一个子串命中时停止检查。这层过滤无法隔离 Shell 对文件系统的访问。
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked."

    try:
        # 当前线程会等命令结束或超时，拿到结果后才继续请求模型。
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
        # 没有输出也可能执行成功，例如重定向写文件。这里没有把退出码传给模型。
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"

def agent_loop(messages: list):
    # 一次用户提问可能需要多次模型请求，每次请求都带上此前追加的消息。
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages, tools=TOOLS, max_tokens=8000
        )

        # 保留整条回复，后面的工具结果要引用其中的工具调用 ID。
        messages.append({
            "role": "assistant",
            "content": response.content
        })

        # 回复里可以同时有文字和多个工具调用，只执行 tool_use 块。
        tool_calls = [block for block in response.content if block.type == 'tool_use']
        if not tool_calls:
            # 本轮结束，控制权交回下方等待用户输入的循环。
            return

        results = []
        for tool_block in tool_calls:
            output = run_bash(str(tool_block.input['command']))
            # 控制台只预览前 200 个字符，回传给模型的是 run_bash 返回的整个字符串。
            print(output[:200])
            # 即使同一轮两次调用 bash，也能通过不同的 tool_use_id 对应各自的结果。
            results.append({
                "type": "tool_result",
                "tool_use_id": tool_block.id,
                "content": output
            })
        # 按消息协议用 user 角色一次回传这批结果，下一次循环由模型决定是否继续调用工具。
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s01: Agent Loop")
    print("Enter a question, press Enter to send. Type q/quit/exit to quit.")

    # history 在外层循环之外创建，多次提问共用同一个列表。
    history = []
    while True:
        try:
            query = input("请输入您的问题>>").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ('q', 'quit', 'exit'):
            break

        history.append({"role": "user", "content": query})
        agent_loop(history)
        # agent_loop 直接修改传入的列表，因此从最后一条消息中取回答。
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if getattr(block, 'type', None) == 'text':
                    print(block.text)

        print()


