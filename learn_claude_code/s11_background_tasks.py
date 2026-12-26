import atexit
import glob
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()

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

SYSTEM = (
    f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
    "Use tools to solve tasks. "
    "Set run_in_background to true only for independent Bash commands."
)


_shell_processes: set[subprocess.Popen] = set()
_shell_process_lock = threading.RLock()


def _stop_process_group(process: subprocess.Popen):
    """Stop a shell process and its children (cross-platform).

    POSIX uses process-group signals (SIGTERM then SIGKILL). Windows has
    neither ``os.killpg`` nor ``signal.SIGKILL``, so it falls back to
    ``Popen.terminate()`` / ``Popen.kill()``.
    """
    if os.name =='nt':
        for stop in (process.terminate, process.kill):
            if process.poll() is not None:
                return
            try:
                stop()
            except OSError:
                return
            try:
                process.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                continue
        return

    # SIGKILL is POSIX-only; fall back to SIGTERM on platforms without it.
    for sig in (signal.SIGTERM, getattr(signal, "SIGKILL", signal.SIGTERM)):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, OSError):
            return
        time.sleep(0.05)

def _stop_all_shell_processes():
    # 锁内复制进程列表，锁外等待进程结束，避免清理期间长时间占用登记进程的锁。
    with _shell_process_lock:
        processes = list(_shell_processes)
    for process in processes:
        _stop_process_group(process)

def _handle_termination_signal(signum, _frame):
    _stop_all_shell_processes()
    raise SystemExit(128 + signum)


atexit.register(_stop_all_shell_processes)
signal.signal(signal.SIGTERM, _handle_termination_signal)

def _run_bash_process(command: str) -> tuple[str, int | None]:
    process = None
    try:
        # 在 POSIX 上让 Shell 建立独立会话，清理时可以按进程组向它和同组子进程发信号。
        popen_kwargs = {} if os.name == "nt" else {"start_new_session": True}
        #
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            **popen_kwargs
        )
        with _shell_process_lock:
            _shell_processes.add(process)
        # Popen 创建进程后就返回，communicate 会在调用它的线程中等待结束并读取两路输出。
        stdout, stderr = process.communicate(timeout=120)
        output = (stdout + stderr).strip()
        return (output[:50000] if output else "(no output)"), process.returncode
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)", None
    except OSError as error:
        return f"Error: {type(error).__name__}: {error}", None

    # 即使因超时或异常提前返回，也会先进入 finally 清理进程和登记信息。
    finally:
        if process is not None:
            _stop_process_group(process)
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
            with _shell_process_lock:
                _shell_processes.discard(process)


def _format_bash_result(output: str, exit_code: int | None) -> str:
    if exit_code in (0, None):
        return output
    return f"Error: command exited with status {exit_code}\n{output}"


def run_bash(command: str, run_in_background: bool = False) -> str:
    # 前台调用会在当前线程等待。是否另开线程由 execute_tool 在进入这里之前决定。
    return _format_bash_result(*_run_bash_process(command))


def run_read(path: str, limit: int | None = None) -> str:
    try:
        file_path = (WORKDIR / path).resolve()
        lines =file_path.read_text(encoding="utf-8").splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    try:
        file_path = (WORKDIR / path).resolve()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote to {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = (WORKDIR / path).resolve()
        text = file_path.read_text(encoding="utf-8")
        if old_text not in text:
            return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


def run_glob(pattern: str) -> str:
    try:
        matches = sorted({
            match
            for match in glob.glob(pattern, root_dir=WORKDIR, recursive=True)
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
        })
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as e:
        return f"Error: {e}"


TOOLS = [
    {
        "name": "bash",
        "description": "Run a shell command.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                },
                "run_in_background": {
                    "type": "boolean",
                }
            },
            "required": ["command"],
        }
    },
    {
        "name": "read_file",
        "description": "Read file contents.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                },
                "limit": {
                    "type": "integer",
                }
            },
            "required": ["path"],
        }
    },
    {
        "name": "write_file",
        "description": "Write content to a file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                },
                "content": {
                    "type": "string",
                }
            },
            "required": ["path", "content"],
        }
    },
    {
        "name": "edit_file",
        "description": "Replace exact text in a file once.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                },
                "old_text": {
                    "type": "string",
                },
                "new_text": {
                    "type": "string",
                }
            },
            "required": ["path", "old_text", "new_text"],
        }
    },
    {
        "name": "glob",
        "description": "Find files matching a glob pattern; ** matches recursively.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                }
            },
            "required": ["pattern"],
        }
    }
]

TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
}


HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}

def register_hooks(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None


# 三个门禁:
# 门禁1: 禁用危险操作, 无需用户审批
DENY_LIST = ['rm -rf /', 'sudo', 'shutdown', 'reboot', 'mkfs', 'dd if=', '> /dev/sda']
DESTRUCTIVE_COMMAND_WORD = re.compile(r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])")
DESTRUCTIVE = ['rm ', '> /etc/', 'chmod 777']

def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    return None

def permission_hook(block):
    if block.name == 'bash':
        command = block.input.get('command', '')
        reason = check_deny_list(command)
        if reason:
            print(f"    {reason}")
            return False

        if contains_destructive_command(command) or any(kw in command for kw in DESTRUCTIVE):
            print(f" [permission] Potentially destructive command")
            print(f"    Tool: {block.name}({block.input})")
            choice = input("    Allow? [y/N] ").strip().lower()
            if choice not in ('y', 'yes'):
                return "Permission denied by user"

    if block.name in ('read_file', 'write_file', 'edit_file'):
        path = block.input.get('path', '')
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            print(f" [permission] Access outside workspace")
            print(f"    Tool: {block.name}({block.input})")
            choice = input("    Allow? [y/N] ").strip().lower()
            if choice not in ('y', 'yes'):
                return "Permission denied by user"
    return None

def log_hook(block):
    args_preview = str(list(block.input.values())[:2])[:60]
    print(f" [HOOK] {block.name}({args_preview})")
    return None


def large_output_hook(block, output):
    if len(str(output)) > 100000:
        print(f" [HOOK] Large output from {block.name}: {len(str(output))} chars")
    return None

def context_inject_hook(query: str):
    print(f" [HOOK] UserPromptSubmit: working in {WORKDIR}")


def summary_hook(messages: list):
    tool_count = sum(1 for m in messages
        for b in (m.get("content") if isinstance(m.get("content"), list) else [])
        if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"[HOOK] Stop: session used {tool_count} tool calls")
    return None

register_hooks("UserPromptSubmit", context_inject_hook)
register_hooks("PreToolUse", permission_hook)
register_hooks("PreToolUse", log_hook)
register_hooks("PostToolUse", large_output_hook)
register_hooks("Stop", summary_hook)


def call_tool(block) -> str:
    handler = TOOL_HANDLERS.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
    except Exception as e:
        output = f"Error: {e}"
    return str(output)

class BackgroundManager:
    def __init__(self):
        self.tasks: dict[str, dict] = {}    # 保存任务信息和状态
        self.results: dict[str, str] = {}   # 保存任务执行结果
        self._ready: list[str] = []         # 保存已经完成、等待收集的任务 ID
        self._counter = 0                   # 生成任务编号
        self._lock = threading.Lock()       # 保证线程安全

    # 多线程任务启动
    def start(self, block) -> str:
        if block.name != 'bash':
            raise ValueError("Only Bash commands can run in the background")
        command = block.input.get('command')
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Bash command cannot be empty")

        # 分配编号和登记 running 状态在同一把锁内完成，启动线程前任务记录就已就绪。
        with self._lock:
            self._counter += 1
            task_id = f"bg_{self._counter:04d}"
            self.tasks[task_id] = {
                "tool_use_id": block.id,
                "command": command,
                "status": "running"
            }

        # 创建线程
        thread = threading.Thread(
            target=self._run,           # 指定新线程启动后需要执行的方法。
            args=(task_id, command),    # 指定执行方法需要的参数。
            # daemon=True: 守护线程
            # 当 Python 进程中只剩守护线程时，解释器可以退出，无需等待这些线程执行完成。
            # 因此，如果直接退出当前 Agent，后台任务不保证能够继续完成。
            daemon=True
        )

        try:
            # 启动线程
            thread.start()
        # 线程没能启动时撤销登记，避免留下永远处于 running 状态的任务。
        except Exception:
            with self._lock:
                self.tasks.pop(task_id, None)
            raise
        print(f"    [background] started {task_id}: {command[:60]}")
        return task_id

    def _run(self, task_id: str, command: str):
        try:
            # 等待命令期间不持有管理器锁，主线程仍可提交任务或收集其他任务的结果。
            output, exit_code = _run_bash_process(command)
            result = _format_bash_result(output, exit_code)
            status = "completed" if exit_code == 0 else "failed"
        except Exception as e:
            result = f"Error: {type(e).__name__}: {e}"
            status = "failed"

        # 在同一个临界区内更新状态、写入结果并登记完成编号，收集方不会读到半更新的记录。
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None:
                return
            task['status'] = status
            self.results[task_id] = result
            self._ready.append(task_id)

    # 主线程收集后台任务结果
    def collect(self) -> list[str]:
        with self._lock:
            ready = []
            # 按完成通知的入队顺序取出结果，同时移除对应记录，下一次收集不会重复投递。
            for task_id in self._ready:
                task = self.tasks.pop(task_id, None)
                result = self.results.pop(task_id, "")
                if task is not None:
                    ready.append((task_id, task, result))
            self._ready.clear()

        # 释放锁后再拼接通知，发给模型的摘要最多包含结果的前 500 个字符。
        notifications = []
        for task_id, task, result in ready:
            notifications.append(
                f"<task_notification>\n"
                f"  <task_id>{task_id}</task_id>\n"
                f"  <status>{task['status']}</status>\n"
                f"  <command>{task['command']}</command>\n"
                f"  <summary>{result[:500]}</summary>\n"
                f"</task_notification>"
            )
            print(f"    [background] collected {task_id}: {task['status']}")
        return notifications


BACKGROUND = BackgroundManager()
background_tasks = BACKGROUND.tasks
background_results = BACKGROUND.results

# 判断是否允许后台执行
def should_run_background(tool_name: str, tool_input: dict) -> bool:
    # 只有 bash 显式传入布尔值 True 才走后台分支，字符串 "true" 不满足条件。
    return (
        tool_name == 'bash'
        and tool_input.get('run_in_background') is True
    )

def start_background_task(block) -> str:
    return BACKGROUND.start(block)

def collect_background_results() -> list[str]:
    return BACKGROUND.collect()

# 将后台执行结果注入到上下文
def inject_background_results(messages: list) -> int:
    notifications = collect_background_results()
    if not notifications:
        return 0

    # 启动时已经回传过 tool_result，完成通知作为补充文本发送，避免重复响应同一个调用 ID。
    blocks = [{"type": "text", "text": item} for item in notifications]
    if messages and messages[-1].get("role") == "user":
        content: str = messages[-1].get("content", "")

        # 如果最新消息已包含工具结果，就把通知追加在这些结果之后。
        if isinstance(content, list):
            content.extend(blocks)
        else:
            messages[-1]["content"] = [
                {
                    "type": "text",
                    "text": str(content)
                },
                *blocks
            ]
    else:
        messages.append({"role": "user", "content": blocks})

    return len(notifications)


def execute_tool(block) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked is not None:
        return str(blocked)

    if should_run_background(block.name, block.input):
        try:
            # 允许后台运行的工具
            task_id = start_background_task(block)
            # 这里立即回传任务编号，表示已启动。最终成功与否要等后台线程拿到退出码。
            output = (
                f"[Background task {task_id} started] "
                "The result will be collected on a later turn."
            )
        except Exception as e:
            output = f"Error: {e}"
    else:
        # 不允许后台运行的工具, 正常执行
        output = call_tool(block)

    trigger_hooks("PostToolUse", block, output)
    return output


def agent_loop(messages: list, active_request: str):
    while True:
        # 每次请求模型前才收集已完成的任务。若程序正在等用户输入，后台完成不会主动唤醒它。
        inject_background_results(messages)
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS,
            max_tokens=8000)

        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [block for block in response.content if block.type == "tool_use"]
        if not tool_calls:
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            return

        results = []
        for block in tool_calls:
            output = execute_tool(block)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s11: Background Tasks - explicit background Bash execution")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            query = input("请输入您的问题>>").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ('q', 'quit', 'exit'):
            break
        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        agent_loop(history, query)
        for block in history[-1]["content"]:
            if getattr(block, 'type', None) == 'text':
                print(block.text)

        print()

























