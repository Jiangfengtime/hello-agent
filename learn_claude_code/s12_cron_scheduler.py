import glob
import json
import os
import re
import secrets
import subprocess
import threading
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()
DURABLE_PATH = WORKDIR / ".scheduled_tasks.json"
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
    "Use schedule_cron for work that should start at a future local time."
)

def run_bash(command: str) -> str:
    try:
        r = subprocess.run(
            command,
            shell=True,
            cwd=WORKDIR,
            capture_output=True,
            text=True, errors="replace",
            timeout=120
        )
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout(120s)"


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


@dataclass
class CronJob:
    id: str
    cron: str
    prompt: str
    # recurring 控制投递后是否保留计划，durable 控制重启后能否从磁盘恢复，两者独立。
    recurring: bool
    durable: bool
    # 从入队到模型首次成功响应之间都算待确认，任务出队后这个标记仍可能为 True。
    pending_delivery: bool = False
    last_fired: str | None = None

# scheduled_jobs 按 ID 保存所有计划，cron_queue 只保存已经到期、尚未取走的任务。
scheduled_jobs: dict[str, CronJob] = {}
cron_queue: list[CronJob] = []
# 普通的 Lock 不支持同一个线程重复获取，会造成死锁。RLock 支持可重入，类似 Java 的 ReentrantLock。
cron_lock = threading.RLock()

# 判断当前时间的某个字段是否匹配
def _cron_field_matches(field: str, value: int) -> bool:
    if field == "*":
        return True
    if field.startswith("*/"):
        # 例如分钟字段 */15 会匹配 0、15、30、45 分，和创建任务的时刻无关。
        return value % int(field[2:]) == 0
    if "," in field:
        # 逗号表示多个候选值，递归复用单项匹配逻辑，例如 1,3-5 会匹配 1、3、4、5。
        return any(_cron_field_matches(part.strip(), value)
                   for part in field.split(","))

    if "-" in field:
        start, end = field.split("-", 1)
        return int(start) <= value <= int(end)
    return value == int(field)

# 判断当前时间是否满足整个表达式
def cron_matches(cron_expr: str, moment: datetime) -> bool:
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        return False
    minute, hour, day, month, weekday = fields
    # Python 用 0 表示周一，转换后用 0 表示周日、1 表示周一。
    cron_weekday = (moment.weekday() + 1) % 7
    if not (
        _cron_field_matches(minute, moment.minute)
        and _cron_field_matches(hour, moment.hour)
        and _cron_field_matches(month, moment.month)
    ):
        return False

    day_matches = _cron_field_matches(day, moment.day)
    weekday_matches = _cron_field_matches(weekday, cron_weekday)
    # 日和星期只有一个受限时按受限项判断，两者都受限时满足任意一个即可。
    if day == "*" and weekday == "*":
        return True
    if day == "*":
        return weekday_matches
    if weekday == "*":
        return day_matches
    return day_matches or weekday_matches

# 校验其中一个字段
def _validate_cron_field(field: str, minimum: int, maximum: int) -> str | None:
    # 校验通过返回 None，失败时返回具体原因，外层再补上字段名。
    if field == "*":
        return None
    if field.startswith("*/"):
        step = field[2:]
        # 注意这里允许步长 0 通过，匹配 */0 时上面的取余操作会抛出除零异常。
        if not step.isdigit() or int(step) < 0:
            return f"Invalid step: {step}"
        return None
    if "," in field:
        # 列表中的每一项都要合法，匹配时只需其中一项命中。
        for part in field.split(","):
            error = _validate_cron_field(part.strip(), minimum, maximum)
            if error:
                return error
        return None
    if "-" in field:
        start, end = field.split("-", 1)
        if not start.isdigit() or not end.isdigit():
            return f"Invalid range: {field}"
        # 先转成整数再比较，分别检查区间方向和上下界，两个端点都包含在范围内。
        start_value, end_value = int(start), int(end)
        if start_value > end_value:
            return f"Range start is greater than end: {field}"
        if start_value < minimum or end_value > maximum:
            return f"Range {field} is outside [{minimum}-{maximum}]"
        return None

    if not field.isdigit():
        return f"Invalid field: {field}"
    value = int(field)
    if value < minimum or value > maximum:
        return f"Value {value} is outside [{minimum}-{maximum}]"
    return None

# 校验整个 Cron 表达式
def validate_cron(cron_expr: str) -> str | None:
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        return f"Expected 5 fields, got {len(fields)}"
    # cron格式: 分 时 日 月 星期
    field_rules = [
        ("minute", 0, 59),
        ("hour", 0, 23),
        ("day-of-month", 1, 31),
        ("month", 1, 12),
        ("day-of-week", 0, 6),
    ]

    # zip 把五个输入字段按位置配对到各自的规则，例如小时的范围是 0 到 23。
    for field, (name, minimum, maximum) in zip(fields, field_rules):
        # 校验其中一个字段
        error = _validate_cron_field(field, minimum, maximum)
        if error:
            return f"{name}: {error}"
    return None

# 持久化定时任务
def save_durable_jobs():
    with cron_lock:
        payload = [
            asdict(job)
            for job in scheduled_jobs.values()
            if job.durable
        ]
        # 在同目录写完临时文件后再替换目标，避免读取方看到只写了一半的 JSON。
        temporary = DURABLE_PATH.with_name(
            f"{DURABLE_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )

        try:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, DURABLE_PATH)
        finally:
            temporary.unlink(missing_ok=True)

def load_durable_jobs():
    if not DURABLE_PATH.exists():
        return
    try:
        payload = json.loads(DURABLE_PATH.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("expected a JSON list")
    except (OSError, json.JSONDecodeError, ValueError) as e:
        print(f"    [cron] could not load {DURABLE_PATH.name}: {e}")
        return

    loaded = 0
    with cron_lock:
        for item in payload:
            try:
                job = CronJob(**item)
                error = validate_cron(job.cron)
                if error:
                    raise ValueError(error)
                if not job.id.startswith("cron_"):
                    raise ValueError("invalid job ID")
                if not job.prompt.strip():
                    raise ValueError("prompt cannot be empty")
            except (TypeError, ValueError) as e:
                print(f"    [cron] skipped invalid save job: {e}")
                continue
            scheduled_jobs[job.id] = job
            # 上次退出前已到期但还没确认的持久化任务直接回到队列，无需再次匹配时间。
            if job.pending_delivery:
                cron_queue.append(job)
            loaded += 1
        if loaded:
            print(f"    [cron] loaded {loaded} durable job(s)")


def new_cron_id() -> str:
    for _ in range(100):
        job_id = f"cron_{secrets.token_hex(4)}"
        if job_id not in scheduled_jobs:
            return job_id
    raise RuntimeError("Could not allocate a cron job ID")

# 创建定时任务
def schedule_job(cron: str, prompt: str, recurring: bool = True, durable: bool = True) -> CronJob | str:
    error = validate_cron(cron)
    if error:
        return error
    if not prompt.strip():
        return "Prompt cannot be empty"

    # 这里已经持有 cron_lock，保存时同一线程还会再次获取它，因此使用可重入锁。
    with cron_lock:
        job = CronJob(
            id=new_cron_id(),
            cron=cron,
            prompt=prompt,
            recurring=recurring,
            durable=durable,
        )
        scheduled_jobs[job.id] = job
        try:
            if durable:
                # 持久化任务
                save_durable_jobs()
        except Exception:
            scheduled_jobs.pop(job.id, None)
            raise

    print(f"    [cron] scheduled {job.id}: {cron} -> {prompt[:60]}")
    return job


def cancel_job(job_id: str) -> str:
    with cron_lock:
        job = scheduled_jobs.get(job_id)
        if job is None:
            return f"Job {job_id} not found"

        # 取消时同时移除计划和队列中的待投递项，先保留原队列以便保存失败时恢复。
        previous_queue = list(cron_queue)
        scheduled_jobs.pop(job_id)
        cron_queue[:] = [queued for queued in cron_queue if queued.id != job_id]
        try:
            if job.durable:
                # 持久化任务
                save_durable_jobs()
        except Exception:
            scheduled_jobs[job_id] = job
            cron_queue[:] = previous_queue
            raise
    print(f"    [cron] cancelled {job_id}")
    return f"Cancelled {job_id}"

# 到期任务入队
def _enqueue_due_job(job: CronJob, minute_marker: str | None = None):
    old_pending = job.pending_delivery
    old_last_fired = job.last_fired
    # 先记录待确认状态和触发分钟，持久化成功后再让消费者看到这项任务。
    job.pending_delivery = True
    if minute_marker is not None:
        job.last_fired = minute_marker
    try:
        if job.durable:
            # 持久化任务
            save_durable_jobs()
    except Exception:
        job.pending_delivery = old_pending
        job.last_fired = old_last_fired
        raise
    cron_queue.append(job)

# 检查任务是否到期
def poll_due_jobs(moment: datetime):
    minute_marker = moment.strftime("%Y-%m-%d %H:%M")
    with cron_lock:
        for job in list(scheduled_jobs.values()):
            try:
                # 前者避免积压重复投递，后者防止任务已确认后又在同一分钟内被轮询命中。
                if job.pending_delivery or job.last_fired == minute_marker:
                    continue
                # 判断当前时间是否满足整个表达式
                if cron_matches(job.cron, moment):
                    # 到期任务入队
                    _enqueue_due_job(job, minute_marker)
                    print(f"    [cron] due {job.id}: {job.prompt[:60]}")
            except Exception as e:
                print(f"    [cron] could not enqueue {job.id}: {e}")

# 获取队列中的任务
def consume_cron_queue() -> list[CronJob]:
    with cron_lock:
        # 在同一把锁内复制并清空队列，取出的这一批由调用方负责确认或放回。
        jobs = list(cron_queue)
        cron_queue.clear()
    return jobs

# 确认任务已投递
def acknowledge_cron_jobs(jobs: list[CronJob]) -> None:
    changed : list[tuple[CronJob, bool]] = []
    removed: list[CronJob] = []
    with cron_lock:
        for delivered in jobs:
            current = scheduled_jobs.get(delivered.id)
            if current is None:
                continue
            changed.append((current, current.pending_delivery))
            # 周期任务清除待确认标记，等待下次匹配。一次性任务从计划表移除。
            if current.recurring:
                current.pending_delivery = False
            else:
                removed.append(current)
                scheduled_jobs.pop(current.id)

        try:
            if any(job.durable for job, _ in changed):
                # 持久化任务
                save_durable_jobs()

        except Exception:
            for job in removed:
                scheduled_jobs[job.id] = job
            for job, pending in changed:
                # 注意这里的 pendingdelivery 与实际字段 pending_delivery 拼写不同，原标记未恢复。
                job.pendingdelivery = pending
            queued_ids = {job.id for job in cron_queue}
            for job, _ in changed:
                if job.id not in queued_ids:
                    cron_queue.append(job)
            raise

# 模型请求失败后恢复任务
def restore_cron_jobs(jobs: list[CronJob]):
    with cron_lock:
        queued_ids = {job.id for job in cron_queue}
        for delivered in jobs:
            # 恢复前再次查询计划表，避免把等待模型期间用户已取消的任务加回来。
            current = scheduled_jobs.get(delivered.id)
            if current is None:
                continue
            current.pending_delivery = True
            if current.id not in queued_ids:
                cron_queue.append(current)
                queued_ids.add(current.id)

# # has_cron_queue() 用于判断当前是否存在已经到期、等待 Agent 消费的定时任务
def has_cron_queue() -> bool:
    with cron_lock:
        return bool(cron_queue)


def run_schedule_cron(cron: str, prompt: str, recurring: bool = True, durable: bool = True) -> str:
    result = schedule_job(cron, prompt, recurring, durable)
    if isinstance(result, str):
        return f"Error: {result}"

    return f"Scheduled {result.id}: {cron} -> {prompt}"


def run_list_crons() -> str:
    with cron_lock:
        jobs = list(scheduled_jobs.values())
    if not jobs:
        return "No cron jobs"

    lines = []
    for job in jobs:
        frequency = "recurring" if job.recurring else "one-shot"
        storage = "durable" if job.durable else "session"
        lines.append(
            f"{job.id}: {job.cron} -> {job.prompt[:60]} "
            f"[{frequency}, {storage}]"
        )
    return "\n".join(lines)

def run_cancel_cron(job_id: str) -> str:
    return cancel_job(job_id)


TOOLS.extend([
    {
        "name": "schedule_cron",
        "description": "Schedule a prompt with a 5-field cron expression.",
        "input_schema": {
            "type": "object",
            "properties": {
                "cron": {"type": "string"},
                "prompt": {"type": "string"},
                "recurring": {"type": "boolean"},
                "durable": {"type": "boolean"},
            },
            "required": ["cron", "prompt"]
        }
    },
    {
        "name": "list_crons",
        "description": "List scheduled cron jobs.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        }
    },
    {
        "name": "cancel_cron",
        "description": "Cancel a cron job by ID.",
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
            },
            "required": ["job_id"],
        }
    }
])

TOOL_HANDLERS.update({
    "schedule_cron": run_schedule_cron,
    "list_crons": run_list_crons,
    "cancel_cron": run_cancel_cron,
})


def execute_tool(block) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    handler = TOOL_HANDLERS.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
    except Exception as e:
        output = f"Error: {e}"
    trigger_hooks("PostToolUse", block, output)
    return str(output)


RUNTIME_STOP = threading.Event()
runtime_threads: list[threading.Thread] = []
runtime_started = False
runtime_lock = threading.Lock()
agent_lock = threading.Lock()
session_history: list = []

# 调度线程循环
def cron_scheduler_loop(stop_event: threading.Event = RUNTIME_STOP):
    # 每秒检查一次当前时间，调度线程只负责入队，停止信号可以提前唤醒 wait。
    while not stop_event.wait(1.0):
        # 检查任务是否到期
        poll_due_jobs(datetime.now())

def agent_loop(messages: list, context: dict | None = None):
    fired = consume_cron_queue()
    # 记下添加定时提示前的历史长度，首次请求失败时只撤销本批追加的消息。
    scheduled_start = len(messages)
    for job in fired:
        # 到期后把 prompt 包装成用户输入，交给与手动提问相同的模型和工具循环处理。
        messages.append({
            "role": "user",
            "content": f"[Scheduled] {job.prompt}"
        })
        print(f"    [cron] delivered {job.id}: {job.prompt[:60]}")

    waiting_for_ack = list(fired)
    while True:
        try:
            response = client.messages.create(
                model=MODEL, system=SYSTEM, messages=messages,
                tools=TOOLS,
                max_tokens=8000)
        except Exception as e:
            if waiting_for_ack:
                del messages[scheduled_start:]
                restore_cron_jobs(waiting_for_ack)
            print(f"    [error] {type(e).__name__}: {e}")
            return context

        messages.append({"role": "assistant", "content": response.content})

        # 首次收到模型回复就确认已投递，此时模型要求的工具可能还没有执行。
        if waiting_for_ack:
            try:
                acknowledge_cron_jobs(waiting_for_ack)
            except Exception as e:
                print(f"    [cron] acknowledgement failed: {e}")
            waiting_for_ack = []

        tool_calls = [block for block in response.content if block.type == "tool_use"]
        if not tool_calls:
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            return context

        results = []
        for block in tool_calls:
            output = execute_tool(block)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": results})


def print_latest_assistant_text(messages: list):
    for message in reversed(messages):
        # 注意这里跳过了 assistant 消息，因此可能打印出用户输入或定时提示。
        if message.get("role") == "assistant":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            print(content)
        else:
            for block in content:
                if getattr(block, 'type', None) == 'text':
                    print(block.text)
                elif isinstance(block, dict) and block.get("type") == "text":
                    print(block.get("text", ""))
        return

def run_agent_turn_locked(user_query: str | None = None):
    if user_query is not None:
        trigger_hooks("UserPromptSubmit", user_query)
        session_history.append({"role": "user", "content": user_query})
    agent_loop(session_history)
    print_latest_assistant_text(session_history)
    print()

# 消费到期任务
def queue_processor_loop(stop_event: threading.Event = RUNTIME_STOP):
    while not stop_event.wait(0.2):
        # 主线程正在处理用户输入时不阻塞等待，下一次轮询再尝试获取执行锁。
        if not has_cron_queue() or not agent_lock.acquire(blocking=False):
            continue
        try:
            # 拿锁前后队列可能变化，手动提问触发的 agent_loop 也会取走到期任务。
            if has_cron_queue():
                run_agent_turn_locked()
        finally:
            agent_lock.release()

def start_runtime_threads():
    global runtime_started
    with runtime_lock:
        if runtime_started:
            return
        # 先恢复持久化任务，再分别启动负责检查时间和负责调用 Agent 的线程。
        load_durable_jobs()
        RUNTIME_STOP.clear()
        # 启动两个后台线程
        runtime_threads.extend([
            threading.Thread(
                target=cron_scheduler_loop,
                name="cron-scheduler",
                daemon=True,
            ),
            threading.Thread(
                target=queue_processor_loop,
                name="cron-queue-processor",
                daemon=True,
            )
        ])
        for thread in runtime_threads:
            thread.start()
        runtime_started = True


def stop_runtime_threads():
    global runtime_started
    with runtime_lock:
        if not runtime_started:
            return
        RUNTIME_STOP.set()
        for thread in runtime_threads:
            thread.join(timeout=1)
        runtime_threads.clear()
        runtime_started = False

if __name__ == "__main__":
    print("s12: Cron Scheduler - run prompts on a local schedule")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    start_runtime_threads()

    try:
        while True:
            try:
                query = input("请输入您的问题>>").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query.strip().lower() in ('q', 'quit', 'exit'):
                break
            # 只在执行一轮对话时持锁，等待键盘输入期间后台线程也可以使用共享历史。
            with agent_lock:
                run_agent_turn_locked(query)
    finally:
        stop_runtime_threads()
















