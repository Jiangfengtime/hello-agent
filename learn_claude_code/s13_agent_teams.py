import fcntl
import json
import os
import random
import re
import secrets
import select
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List

from anthropic import Anthropic
from dotenv import load_dotenv


load_dotenv(override=True)

WORKDIR = Path.cwd()
BASE_URL = os.getenv("ANTHROPIC_BASE_URL")
API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = os.getenv("ANTHROPIC_MODEL")
client = Anthropic(base_url=BASE_URL, auth_token=API_KEY)

TASKS_DIR = WORKDIR / ".tasks"
TASKS_ROOT = TASKS_DIR.resolve()
TASK_ID_PATTERN = re.compile(r"^task_[0-9a-f]{8}$")
task_lock = threading.RLock()
TASK_LOCK_PATH = TASKS_DIR / ".lock"
# 每个线程各自记录进入任务锁的层数，另一个线程不会继承当前线程的嵌套深度。
_task_store_state = threading.local()

# 保存 Agent 正在处理的任务和目录
teammate_assignments: dict[str, dict[str, object]] = {}

# 标识当前工作分配版本
# 版本号 assignment_versions 用于标识 Agent 当前是第几次任务分配状态变更，主要用于防止旧的审批结果影响新的任务
assignment_versions: dict[str, int] = {}


# task_store_lock() 的核心作用是保证多个Agent并发操作
# 任务数据时的线程安全和进程间互斥，避免重复领取任务、任务状态覆盖等问题
@contextmanager
def task_store_lock():
    # 获取锁
    with task_lock:
        # getattr(对象, 属性名称, 默认值): 表示尝试获取对象的属性，如果属性不存在就返回默认值。
        depth = getattr(_task_store_state, "depth", 0)
        # 例如 claim_task 内部还会调用 save_task，同一线程再次进入时复用外层的文件锁。
        if depth == 0:
            TASKS_DIR.mkdir(parents=True, exist_ok=True)
            handle = TASK_LOCK_PATH.open("a+", encoding="utf-8")
            # 进程间文件锁: 创建排他锁
            # LOCK_EX: 排他锁; LOCK_SH: 共享锁; LOCK_UN: 释放锁; LOCK_NB: 非阻塞模式
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            # 保存文件对象: 保存当前线程持有的文件对象，保证后续能够找到它并释放锁
            _task_store_state.handle = handle
        _task_store_state.depth = depth + 1
        try:
            # 这里把执行权交给调用方的 with 代码块，锁仍然持有。离开该块时自动恢复并执行 finally。
            yield
        finally:
            # 减少锁的嵌套深度
            _task_store_state.depth -= 1
            # 判断是否为最外层
            if _task_store_state.depth == 0:
                handle = _task_store_state.handle
                # 进程间文件锁: 释放锁
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()
                del _task_store_state.handle


def advance_assignment_version(owner: str):
    with task_lock:
        # ① 当前Agent的版本号 +1
        assignment_versions[owner] = assignment_versions.get(owner, 0) + 1
        # 任务分配变化后，之前的计划审批失效。通过 globals 查找是为了兼容协作状态尚未初始化的情况。
        gates = globals().get("plan_gates")
        request_ids = globals().get("plan_request_ids")
        team = globals().get("team_lock")
        if team is not None:
            team.acquire()
        try:
            # ② 如果需要审批，重置为待提交计划状态
            if (isinstance(gates, dict)
                and owner in gates
                and gates[owner] != 'not_required'
            ):
                gates[owner] = "required"
            # ③ 清除旧的审批请求ID
            if isinstance(request_ids, dict):
                request_ids.pop(owner, None)
        finally:
            if team is not None:
                team.release()

# 定义任务结构
@dataclass
class Task:
    id: str
    subject: str
    description: str
    status: str
    owner: str | None
    blockedBy: list[str]
    worktree: str | None = None

def _task_path(task_id: str) -> Path:
    if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
        raise ValueError(f"Invalid task id: {task_id!r}")

    path = (TASKS_DIR / f"{task_id}.json").resolve()
    if (not TASKS_ROOT.is_relative_to(WORKDIR.resolve())
            or not path.is_relative_to(TASKS_ROOT)
    ):
        raise ValueError(f"Invalid task id: {task_id!r}")
    return path

# 创建任务
def create_task(subject: str, description: str = "") -> Task:
    subject = subject.strip()
    if not subject:
        raise ValueError("Task subject cannot be empty")
    with task_store_lock():
        for _ in range(100):
            task = Task(
                id = f"task_{secrets.token_hex(4)}",
                subject = subject,
                description = description,
                status="pending",
                owner = None,
                blockedBy = []
            )
            try:
                with _task_path(task.id).open("x", encoding="utf-8") as handle:
                    json.dump(asdict(task), handle, indent=2)
                return task
            except FileExistsError:
                continue
    raise RuntimeError("Could not allocate a unique task id")

def _task_depends_on(task_id: str, target_id: str) -> bool:
    pending = [task_id]
    visited = set()
    while pending:
        current = pending.pop()
        if current == target_id:
            return True
        if current in visited:
            continue
        visited.add(current)
        pending.extend(load_task(current).blockedBy)
    return False

def update_task(task_id: str, addBlockedBy: list[str]) -> Task:
    if not isinstance(addBlockedBy, list):
        raise ValueError("addBlockedBy must be a list if task ids")
    with task_store_lock():
        task = load_task(task_id)
        if task.status !='pending' or task.owner is not None:
            raise ValueError(f"Task {task_id} dependencies can only be updated while pending and unowned")

        dependencies = list(dict.fromkeys(addBlockedBy))
        for dependency in dependencies:
            if dependency == task_id:
                raise ValueError("Task cannot depend on itself")
            if not _task_path(dependency).is_file():
                raise ValueError(f"Dependency not found: {dependency}")
            if dependency not in task.blockedBy and _task_depends_on(dependency, task_id):
                raise ValueError(f"Dependency cycle detected: {task_id} -> {dependency}")

        task.blockedBy.extend(
            dependency for dependency in dependencies if dependency not in task.blockedBy
        )
        save_task(task)
        return task

# 保存任务
def save_task(task: Task):
    with task_store_lock():
        path = _task_path(task.id)
        # 锁保护读改写过程，临时文件加原子替换让读取方看到完整的旧版本或新版本。
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            temporary.write_text(json.dumps(asdict(task), indent=2), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

def load_task(task_id: str) -> Task:
    with task_lock:
        data = json.loads(_task_path(task_id).read_text(encoding="utf-8"))
        task = Task(**data)
        if task.id != task_id:
            raise ValueError(f"Task file id does not match {task_id}")
        if task.status not in {"pending", "in_progress", "completed"}:
            raise ValueError(f"Invalid task status: {task.status}")
        return task

def list_tasks() -> list[Task]:
    with task_lock:
        if not TASKS_DIR.exists():
            return []
        if not TASKS_ROOT.is_relative_to(WORKDIR.resolve()):
            raise ValueError("Tasks directory escapes workspace")
        return [load_task(path.stem) for path in sorted(TASKS_DIR.glob("task_*.json"))]

def get_task(task_id: str) -> str:
    task = load_task(task_id)
    return json.dumps(asdict(task), indent=2)

def can_start(task_id: str) -> bool:
    task = load_task(task_id)
    for dep_id in task.blockedBy:
        try:
            dep_path = _task_path(dep_id)
        except ValueError:
            return False
        if not dep_path.exists():
            return False
        if load_task(dep_id).status != "completed":
            return False
    return True

def _owner_in_progress(owner: str) -> Task | None:
    return next((task for task in list_tasks()
        if task.status == 'in_progress' and task.owner == owner), None)

def _incomplete_dependencies(task: Task) -> list[str]:
    incomplete = []
    for dep_id in task.blockedBy:
        try:
            dep_path = _task_path(dep_id)
        except ValueError:
            incomplete.append(dep_id)
            continue
        if not dep_path.exists() or load_task(dep_id).status != "completed":
            incomplete.append(dep_id)
    return incomplete

# 任务分配: 领取任务
def claim_task(task_id: str, owner: str = "agent") -> str:
    # 将检查、设置负责人和保存放在同一个临界区，两名队友同时抢任务时，后进入者会读到新状态。
    with task_store_lock():
        task = load_task(task_id) # 读取已持久化的任务。
        if task.status != 'pending':
            return f"Task {task_id} is {task.status}, cannot claim"
        if task.owner:
            return f"Task {task_id} is already owned by {task.owner}"
        # 先查本轮的内存绑定，再查磁盘上的进行中任务，防止同一负责人同时占用两项工作。
        assignment = teammate_assignments.get(owner)
        if assignment:
            return (f"Owner {owner} must finish the current work turn for "
                    f"{assignment['task_id']} before claiming another task")
        current = _owner_in_progress(owner)
        if current:
            return (f"Owner {owner} must complete {current.id} before "
                    "claiming another task")
        if not can_start(task_id):
            return f"Blocked by: {_incomplete_dependencies(task)}"
        cwd, error = task_worktree_cwd(task)
        if error:
            return f"Cannot claim {task_id}: {error}"
        task.owner = owner
        task.status = "in_progress"
        save_task(task)
        # 任务文件保存进度，内存绑定记录本轮工具应使用的目录。切换任务时一起推进分配版本。
        teammate_assignments[owner] = {"task_id": task.id, "cwd": cwd}
        advance_assignment_version(owner)
    print(f"    [claim] {task.subject} -> in_progress (owner: {owner})")
    return f"Claimed {task.id} ({task.subject})"

# 任务完成: 更新任务状态
def complete_task(task_id: str, owner: str = "agent") -> str:
    # 进入 with 自动调用 __enter__()，离开 with 自动调用 __exit__()。这两个方法负责控制 yield 的暂停和恢复。
    with task_store_lock(): # ① 获取锁，执行到 yield
        # ② 以下代码执行期间一直持有锁
        task = load_task(task_id)
        if task.status != 'in_progress':
            return f"Task {task_id} is {task.status}, cannot complete"
        if task.owner != owner:
            return f"Task {task_id} is owned by {task.owner}, not {owner}; cannot complete"
        # 即使持有任务，也要通过计划审批才能标记完成，防止跳过限制直接提交完成状态。
        gate = globals().get("plan_gates", {}).get(owner, "not_required")
        if gate in {"required", "pending", "rejected"}:
            return f"Task {task_id} cannot complete while plan status is {gate}"
        assignment = teammate_assignments.get(owner)
        if not assignment or assignment.get("task_id") != task.id:
            cwd, error = task_worktree_cwd(task)
            if error:
                return f"Task {task_id} cannot complete: {error}"
            teammate_assignments[owner] = {"task_id": task.id, "cwd": cwd}
        # 完成状态先落盘，目录绑定保留到工作轮次结束，让这一轮剩余的工具仍能使用原目录。
        task.status = "completed"
        save_task(task)
        # 此处会列出所有带依赖且现在可领取的任务，也可能包含此前就已满足条件的任务。
        unblocked = [t.subject for t in list_tasks()
             if t.status == 'pending' and t.blockedBy and can_start(t.id)]

    # ③ 离开 with 代码块，自动恢复 yield，释放锁
    print(f"    [complete] {task.subject}")
    msg = f"Completed {task.id} ({task.subject})"
    if unblocked:
        msg += f'\nUnblocked: {", ".join(unblocked)}'
        print(f"  [unblocked] {', '.join(unblocked)}")
    return msg


WORKTREES_DIR = WORKDIR / ".worktrees"
WORKTREES_ROOT = WORKTREES_DIR.resolve()
VALID_WORKTREE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_worktree_name(name: str) -> str | None:
    if not isinstance(name, str) or not VALID_WORKTREE_NAME.fullmatch(name):
        return ("worktree name must be 1-64 letters, digits, dots, "
                "underscores, or dashes, and start with a letter or digit")
    if name in {".", ".."} or ".." in name:
        return "worktree name cannot contain '..'"
    return None

def _worktree_path(name: str) -> Path:
    path = (WORKTREES_ROOT / name).resolve()
    if (not WORKTREES_ROOT.is_relative_to(WORKDIR.resolve())
        or not path.is_relative_to(WORKTREES_ROOT)
        or path == WORKTREES_ROOT
    ):
        raise ValueError(f"worktree path escapes directory: {name!r}")
    return path

def _worktree_branch(name: str) -> str:
    return f"wt/{name}"

def _run_git(args: list[str], cwd: Path | None = None) -> tuple[bool, str]:
    try:
        result = subprocess.run(["git", *args], cwd = cwd or WORKDIR, capture_output = True,
            text = True, errors = "replace", timeout = 30,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"{type(e).__name__}: {e}"
    output = (result.stdout + result.stderr).strip()
    return result.returncode == 0, output or "(no output)"

def run_git(args: list[str], cwd: Path | None = None) -> tuple[bool, str]:
    ok, output = _run_git(args, cwd)
    return ok, output[:5000]

def _registered_worktrees() -> tuple[dict[Path, dict[str, str]], str | None]:
    ok, output = _run_git(["worktree", "list", "--porcelain"])
    if not ok:
        return {}, f"cannot read git worktree registry: {output}"
    entries: dict[Path, dict[str, str]] = {}
    current: dict[str, str] = {}
    for line in output.splitlines() + [""]:
        if not line:
            raw_path = current.get("worktree")
            if raw_path:
                entries[Path(raw_path).resolve()] = current
            current = {}
            continue
        key, _, value = line.partition(" ")
        current[key] = value
    return entries, None


def _registered_worktree(name: str) -> tuple[Path | None, str | None]:
    try:
        path = _worktree_path(name)
    except ValueError as e:
        return None, str(e)

    entries, error = _registered_worktrees()
    if error:
        return None, error
    if path not in entries:
        return None, f"worktree '{name}' is not registered with Git"
    # 除了检查目录是否存在于 Git 登记表，还要核对它检出的分支，防止在错误分支上工作。
    expected_branch = f"refs/heads/{_worktree_branch(name)}"
    if entries[path].get("branch") != expected_branch:
        return None, (f"worktree '{name}' is not registered on expected "
                      f"branch '{_worktree_branch(name)}'")
    return path, None

# 根据任务绑定的 Worktree 获取工作目录
def task_worktree_cwd(task: Task) -> tuple[Path, str | None]:
    if not task.worktree:
        return WORKDIR, None
    path, error = _registered_worktree(task.worktree)
    return (path or WORKDIR), error

def assignment_cwd(owner: str) -> Path:
    with task_lock:
        assignment = teammate_assignments.get(owner)
        task = _owner_in_progress(owner)
        # 进程重启后内存映射可能为空，可以从持久化的进行中任务重建当前目录绑定。
        if task and (not assignment or assignment.get("task_id") != task.id):
            cwd, error = task_worktree_cwd(task)
            if error:
                raise ValueError(error)
            assignment = {"task_id": task.id, "cwd": cwd}
            teammate_assignments[owner] = assignment
        elif not assignment:
            return WORKDIR
        task = load_task(str(assignment["task_id"]))
        if task.status not in {"in_progress", "completed"} or task.owner != owner:
            raise ValueError(f"Assignment for {owner} is no loger active")
        cwd, error = task_worktree_cwd(task)
        if error:
            raise ValueError(error)
        # 本轮目录与领取时不一致就报错，避免后续工具悄悄切换到另一个工作区。
        if cwd.resolve() != Path(assignment["cwd"]).resolve():
            raise ValueError(f"Assignment ced changed for task {task.id}")
        return cwd


def release_completed_assignment(owner: str) -> bool:
    with task_lock:
        assignment = teammate_assignments.get(owner)
        if not assignment:
            return False
        task = load_task(str(assignment["task_id"]))
        if task.status != 'completed' or task.owner != owner:
            return False
        # 正常收尾只清除已完成任务的内存绑定，磁盘上的 completed 状态和负责人保持不变。
        teammate_assignments.pop(owner, None)
        advance_assignment_version(owner)
        if owner in globals().get("plan_gates", {}):
            globals()["plan_gates"][owner] = "not_required"
        return True


# release_teammate_assignment() 的作用是解除 Agent 当前的任务绑定关系，
# 并将未完成的任务退回任务池，允许其他 Agent 重新领取。
def release_teammate_assignment(owner: str):
    with task_lock:
        try:
            # 查找当前Agent正在执行的任务
            task = _owner_in_progress(owner)
            if task:
                # 将未完成的任务退回任务池
                task.status = "pending"
                task.owner = None
                # 退回的是任务领取状态，已写入工作目录的代码不会随之回滚。
                save_task(task)
        finally:
            # 清除Agent与任务的绑定关系
            teammate_assignments.pop(owner, None)
            # 更新版本号，使旧审批失效
            advance_assignment_version(owner)
            # 重置审批状态
            if owner in globals().get("plan_gates", {}):
                globals()["plan_gates"][owner] = "not_required"

# create_worktree() 的作用是为指定任务创建独立的 Git 工作目录和分支，让多个 Agent 可以同时开发，减少文件修改冲突
def create_worktree(name: str, task_id: str) -> str:
    """
    工作目录隔离: 创建独立 Git 工作目录
    注意，Worktree 是与任务绑定的，而非直接与 Agent 绑定。

    Args:
        name: 工作目录名称
        task_id: 需要绑定的任务 ID

    Returns:

    """
    error = validate_worktree_name(name)
    if error:
        return f"Error: {error}"
    # ① 生成目录路径和分支名称
    try:
        path = _worktree_path(name)
        task_path = _task_path(task_id)
    except ValueError as e:
        return f"Error: {e}"
    branch = _worktree_branch(name)

    with task_lock:
        if not task_path.exists():
            return f"Error: Task {task_id} does not exist"
        # ② 校验任务状态
        task = load_task(task_id)
        # 在任务被领取之前绑定目录，避免队友执行到一半时切换工作位置。
        if task.status != 'pending' or task.owner is not None:
            return f"Error: Task {task_id} must be pending and unowned"
        if task.worktree:
            return f"Error: Task {task_id} already uses worktree '{task.worktree}'"
        if any(t.worktree == name for t in list_tasks() if t.id != task_id):
            return f"Error: Worktree '{name}' is already bound to another task'"
        if path.exists():
            return f"Error: Worktree path already exists: {path}"

        # WORKDIR 必须恰好是 Git 仓库根目录，从仓库内的子目录启动也可能在这里失败。
        ok, root = run_git(['rev-parse', '--show-toplevel'])
        if not ok or Path(root).resolve() != WORKDIR.resolve():
            return f"Error: Working directory must be the root of a Git repository"
        ok, branch_check = run_git(['check-ref-format', '--branch', branch])
        if not ok:
            return f"Error: Invalid worktree branch '{branch}': {branch_check}"
        exists, _ = run_git(['show-ref', '--verify', '-quiet', f'refs/heads/{branch}'])

        if exists:
            return f"Error: Branch '{branch}' already exists"
        entries, registry_error = _registered_worktrees()
        if registry_error:
            return f"Error: {registry_error}"
        if path in entries:
            return f"Error: Worktree path is already registered: {path}"

        WORKTREES_DIR.mkdir(parents=True, exist_ok=True)

        # ③ 创建 Git Worktree
        # 相当于: git worktree add -b wt/backend .worktrees/backend HEAD
        # HEAD 指向当前提交，新目录初始内容来自该提交，原目录里尚未提交的修改不会自动复制。
        ok, result = run_git(['worktree', 'add', '-b', branch, str(path), "HEAD"])

        if not ok:
            # Git 报错后分别检查目录、登记记录和分支，部分创建成功时保留现场供人工处理。
            entries, registry_error = _registered_worktrees()
            branch_exists, _ = run_git(['show-ref', '--verify', '-quiet', f'refs/heads/{branch}'])
            artifacts = []
            if path.exists():
                artifacts.append(f"checkout path '{path}'")
            if registry_error is None and path in entries:
                artifacts.append("registered Git worktree")
            if branch_exists:
                artifacts.append(f"branch '{branch}'")
            if artifacts:
                return (
                    "Partial operation: git worktree add reported an error "
                    f"after leaving {', '.join(artifacts)}. Task {task_id} "
                    "remains unbound and no Git data was deleted. Run "
                    f"`git worktree list`, inspect '{path}' and '{branch}', "
                    "then keep or remove those artifacts manually after "
                    f"preserving any work. Git error: {result}"
                )
            return f"Git error: {result}"

        # Git 操作与任务文件写入是两个独立步骤，后者失败时工作树可能已存在但还未绑定。
        try:
            # ④ 将工作目录绑定到任务
            task.worktree = name
            save_task(task)
        except Exception as e:
            return (f"Partial success: Worktree '{name}' was created at "
                    f"{path} on branch '{branch}', but task binding failed: "
                    f"{e}. Git data was retained for manual recovery.")

    print(f"  [worktree] created: {name} at {path}[")
    return f"Worktree '{name}' created at {path} for task {task_id}"

def remove_worktree(name: str, discard_changes: bool = False) -> str:
    error = validate_worktree_name(name)
    if error:
        return f"Error: {error}"

    with task_lock:
        path, error =  _registered_worktree(name)
        if error:
            return f"Error: {error}"
        bound = [task for task in list_tasks() if task.worktree == name]
        if not bound:
            return f"Error: Worktree '{name}' not bound to any task"
        active = [task for task in bound if task.status != 'completed']
        # 注意 active 为空时才会进入此分支，此时访问 active[0] 会越界。
        if not active:
            return (f"Error: Worktree '{name}' is bound to active task "
                    f"{active[0].id}; complete it before removal")
        # 任务已完成时，本轮仍可能有工具在使用该目录，因此还要检查内存绑定。
        leased = [owner for owner, assignment in teammate_assignments.items()
                  if Path(assignment['cwd']).resolve() == path.resolve()]
        if leased:
            return (f"Error: Worktree '{name}' is still in use by "
                    f"{', '.join(sorted(leased))}; wait for the turn to end")
        ok, status = run_git(['status', '--porcelain', '--ignored'], cwd=path)

        if not ok:
            return f"Error: Cannot verify worktree '{name}' status: {status}"
        if status != '(no output)' and not discard_changes:
            changed = len([line for line in status.splitlines() if line.strip()])
            return (f"Error: Worktree '{name}' has {changed} uncommitted "
                    "change(s); preserve or discard them manually")

        args = ['worktree', 'remove']
        if discard_changes:
            args.append('--force')
        args.append(str(path))
        ok, result = run_git(args)
        if not ok:
            return f"Git error: {result}"

        # Git 移除工作目录后再清除任务文件里的绑定，分支仍保留在仓库中。
        try:
            for task in bound:
                task.worktree = None
                save_task(task)
        except Exception as e:
            return (f"Partial success: Worktree '{name}' was removed and "
                    f"branch '{_worktree_branch(name)}' retained, but task "
                    f"unbinding failed: {e}. Manual recovery is required.")

    print(f"  [worktree] removed: {name}; branch retained")
    return f"Worktree '{name}' removed; branch '{_worktree_branch(name)}' retained"



ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix"
    "Bash or PowerShell sync"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)

PROMPT_SECTIONS = {
    "identity": f"You are a coding agent. Act, don't explain. Environment: {ENVIRONMENT_PROMPT}.",
    "tools": "Available tools: bash, read_file, write_file, edit_file, glob, "
             "create_task, update_task, list_tasks, get_task, claim_task, "
             "complete_task, "
             "spawn_teammate, list_teammates, send_message, request_shutdown, "
             "request_plan, review_plan, create_worktree.",
    "tasks": (
        "Create all task nodes first. Only after create_task returns "
        "runtime-generated IDs, use update_task with those exact IDs to add "
        "dependencies. Only the Lead changes task dependencies."
    ),
    "teams": (
        "When parallel work would help, first propose a small team with clear "
        "responsibilities and wait for the user's confirmation. Do not call "
        "spawn_teammate before the user confirms. After confirmation, delegate "
        "independent work by creating a Task for each parallel change. Pass "
        "task_id to spawn_teammate when assigning ready work, then "
        "create a task-bound worktree only when a separate working directory "
        "would prevent conflicting edits. A teammate must complete its current "
        "Task before claiming another. A worktree changes tool default cwd "
        "only; it is not a sandbox. Worktree removal stays with the host or "
        "user. After spawning a teammate, end the current turn instead of "
        "polling its status; the runtime will deliver team events and wake the "
        "Lead. React to those events, and shut teammates down when "
        "coordination is complete."
    ),
    "workspace": f"Working directory: {WORKDIR}",
}


SYSTEM = "\n\n".join(PROMPT_SECTIONS.values())


def safe_path(p: str, cwd: Path | None = None) -> Path:
    base = (cwd or WORKDIR).resolve()
    path = (base / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str, cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd= cwd or WORKDIR,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120
        )
        output = (result.stdout + result.stderr).strip()
        output = output[:50000] if output else "(no output)"
        if result.returncode:
            return f"Error: command exited with status {result.returncode}\n{output}"
        return output
    except subprocess.TimeoutExpired:
        return "Error: Timeout(120s)"


def run_read(path: str, limit: int | None = None, cwd: Path | None = None) -> str:
    try:
        lines = safe_path(path, cwd).read_text(encoding="utf-8").splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str, cwd: Path | None = None) -> str:
    try:
        fp = safe_path(path, cwd)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str, cwd: Path | None = None) -> str:
    try:
        fp = safe_path(path, cwd)
        content = fp.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count != 1:
            return f"Error: Expected 1 occurrence, found {count}"
        fp.write_text(content.replace(old_text, new_text), encoding="utf-8")
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"

def run_glob(pattern: str, cwd: Path | None = None) -> str:
    try:
        base = (cwd or WORKDIR).resolve()
        matches = [
            str(path.relative_to(base))
            for path in sorted(base.glob(pattern))
            if path.resolve().is_relative_to(base)
        ]
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) or "No files found"
    except Exception as e:
        return f"Error: {e}"


def _agent_cwd() -> tuple[Path | None, str | None]:
    try:
        return assignment_cwd("agent"), None
    except (FileNotFoundError, ValueError) as e:
        return None, f"Error: Invalid task assignment: {e}"


def run_agent_bash(command: str) -> str:
    cwd, error = _agent_cwd()
    return error or run_bash(command, cwd)

def run_agent_read(path: str, limit: int | None = None) -> str:
    cwd, error = _agent_cwd()
    return error or run_read(path, limit, cwd)

def run_agent_write(path: str, content: str) -> str:
    cwd, error = _agent_cwd()
    return error or run_write(path, content, cwd)

def run_agent_edit(path: str, old_text: str, new_text: str) -> str:
    cwd, error = _agent_cwd()
    return error or run_edit(path, old_text, new_text, cwd)


def run_agent_glob(pattern: str) -> str:
    cwd, error = _agent_cwd()
    return error or run_glob(pattern, cwd)

def run_create_task(subject: str, description: str = "") -> str:
    task = create_task(subject, description)
    print(f"    [create] {task.subject}")
    return f"Created {task.id}: {task.subject}"

def run_update_task(task_id: str, addBlockedBy: list[str]) -> str:
    try:
        task = update_task(task_id, addBlockedBy)
    except ValueError as e:
        return f"Error: {e}"
    except FileNotFoundError:
        return f"Error: Task {task_id} not found"
    dependencies = ", ".join(addBlockedBy) or "(none)"
    print(f"    [update] {task.subject} blockedBy: {dependencies}")
    return f"Updated {task.id} blockedBy: {dependencies}"

def run_list_tasks() -> str:
    tasks = list_tasks()
    if not tasks:
        return "No tasks. Use create_task to add some."
    lines = []
    for t in tasks:
        icon = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}.get(t.status, "[?]")
        deps = f" (blockedBy: {', '.join(t.blockedBy)})" if t.blockedBy else ""
        owner = f" (owner: {t.owner})" if t.owner else ""
        worktree = f" (worktree: {t.worktree})" if t.worktree else ""
        lines.append(f"   {icon} {t.id}: {t.subject} "
                     f"[{t.status}]{owner}{deps}{worktree}")
    return "\n".join(lines)

def run_get_task(task_id: str) -> str:
    try:
        return get_task(task_id)
    except ValueError as e:
        return f"Error: {e}"
    except FileNotFoundError:
        return f"Error: Task {task_id} not found"


# 主 Agent 在任务表里使用 owner="agent"，在消息总线里使用收件人名称 "lead"。
def run_claim_task(task_id: str) -> str:
    try:
        return claim_task(task_id, owner="agent")
    except ValueError as e:
        return f"Error: {e}"
    except FileNotFoundError:
        return f"Error: Task {task_id} not found"

def run_complete_task(task_id: str) -> str:
    try:
        return complete_task(task_id, owner="agent")
    except ValueError as e:
        return f"Error: {e}"
    except FileNotFoundError:
        return f"Error: Task {task_id} not found"


MAILBOX_DIR = WORKDIR / ".mailboxes"
MAILBOX_ROOT = MAILBOX_DIR.resolve()
VALID_AGENT_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
RESERVED_TEAMMATE_NAMES = {"lead", "agent"}


def is_valid_agent_name(name: str) -> bool:
    return bool(VALID_AGENT_NAME.fullmatch(name))

# Agent 之间发送和接收消息
class MessageBus:
    def __init__(self):
        self._lock = threading.RLock()
        # 条件变量和收件箱读写共用一把锁，让检查邮箱与进入等待的过程相互衔接。
        self._changed = threading.Condition(self._lock)

    # 获取指定 Agent 的邮箱路径
    def _path(self, agent: str) -> Path:
        if not is_valid_agent_name(agent):
            raise ValueError(f"Invalid mailbox recipient: {agent!r}")
        path = (MAILBOX_DIR / f"{agent}.jsonl").resolve()
        if not path.is_relative_to(MAILBOX_ROOT):
            raise ValueError(f"Mailbox path escapes directory: {agent!r}")
        return path

    # 读取并移除邮箱文件
    def _read_unlocked(self, agent: str) -> list[dict]:
        # 获取收件箱路径: learn_claude_code/.mailboxes/lead.jsonl
        inbox = self._path(agent)
        if not inbox.exists():
            return []
        msgs = [json.loads(line) for line in inbox.read_text(encoding="utf-8").splitlines() if line.strip()]
        # 删除收件箱文件: unlink() 是 Path 提供的删除文件的方法。
        inbox.unlink()
        return msgs

    # 发送消息
    def send(self, from_agent: str, to_agent: str, content: str,
             msg_type: str = "message", metadata: dict | None = None):
        msg = {
            "from": from_agent,
            "to": to_agent,
            "content": content,
            "type": msg_type,
            "ts": time.time(),
            "metadata": metadata or {}
        }
        # 先将一条 JSON 消息追加到收件人的文件，再通知等待线程。通知本身不携带正文。
        with self._changed:
            MAILBOX_DIR.mkdir(parents=True, exist_ok=True)
            with self._path(to_agent).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(msg, ensure_ascii=True) + "\n")
            # 唤醒等待中的线程
            self._changed.notify_all()
        print(f"    [bus] {from_agent} -> {to_agent}: ({msg_type}) {content[:50]}")

    # 加锁读取消息
    def read_inbox(self, agent: str) -> list[dict]:
        with self._lock:
            return self._read_unlocked(agent)

    # 判断有没有未读消息
    def peek(self, agent: str) -> bool:
        with self._lock:
            inbox = self._path(agent)
            return inbox.exists() and inbox.stat().st_size > 0

    # 等待消息到达
    def wait_for_messages(self, agent: str, timeout: float | None = None) -> list[dict]:
        # 用单调时钟计算总截止时间，其他队友的通知即使频繁唤醒本线程，也不会重置超时。
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            # 所有收件人共用条件变量，被唤醒后还要确认自己的收件箱确实有消息。
            while not self.peek(agent):
                remaining = (None if deadline is None else deadline - time.monotonic())
                if remaining is not None and remaining <= 0:
                    return []
                # wait 在等待期间释放锁，允许发送方写入消息，返回前会重新获取这把锁。
                self._changed.wait(remaining)
            return self._read_unlocked(agent)


BUS = MessageBus()

# active_teammates：记录当前有哪些子 Agent，以及它们的运行状态。
# key: 子 Agent 的名称; value: 子 Agent 的当前状态
active_teammates: dict[str, str] = {}

# 保存计划审批状态
plan_gates: dict[str, str] = {}

# 每个队友只记录当前等待的审批编号，具体请求及处理结果保存在 pending_requests 中。
plan_request_ids: dict[str, str] = {}
team_lock = threading.RLock()

# 协作协议
@dataclass
class ProtocolState:
    request_id: str
    type: str
    sender: str
    target: str
    status: str
    payload: str
    # 同一任务可能被退回后再次领取，任务 ID 加分配版本才能区分两次工作的审批。
    work_version: int | None = None
    task_id: str | None = None
    created_at: float = field(default_factory=time.time)

# pending_requests 是一个全局字典，用来保存 Agent 之间发起的协作请求及其处理状态。
# key: requestId; value: 请求详情对象 ProtocolState
pending_requests: dict[str, ProtocolState] = {}

def new_request_id() -> str:
    while True:
        request_id = f"req_{random.randint(0, 999999):06d}"
        if request_id not in pending_requests:
            return request_id


def match_response(response_type: str, request_id: str, approve: bool, from_agent: str, to_agent: str) -> bool:
    with team_lock:
        # 根据request_id查询原始请求,
        state = pending_requests.get(request_id)
        if not state: #  请求不存在, 则返回False
            print(f"    [protocol] unknown request_id: {request_id}")
            return False
        # 由原请求决定允许的响应类型。例如关闭请求只能由 shutdown_response 确认。
        expected = {
            "shutdown": "shutdown_response",
            "plan_approval": "plan_approval_response",
        }[state.type]
        if response_type != expected: # 请求类型与响应类型是否匹配时, 返回false
            print(f"    [protocol] expected {expected}, got {response_type}")
            return False
        if from_agent != state.target or to_agent != state.sender: # 发送方和接收方如果不匹配, 返回false
            print(f"    [protocol] {request_id} responder mismatch")
            return False
        # 只允许待处理请求变更一次状态，迟到的重复回执不会推翻已经记录的决定。
        if state.status != "pending":
            print(f"    [protocol] {request_id} already {state.status}")
            return False
        state.status = "approved" if approve else "rejected"
    print(f"    [protocol] {request_id} -> {state.status}")
    return True


def consume_lead_inbox() -> list[dict]:
    # 读取Lead收件箱中的所有消息:
    # 从learn_claude_code/.mailboxes/lead.jsonl 路径获取消息
    msgs = BUS.read_inbox("lead")
    for msg in msgs:
        metadata = msg.get("metadata", {})
        request_id = metadata.get("request_id", "")
        if request_id and msg.get("type", "").endswith("_response"):
            # 这个方法负责校验当前响应是否合法，并更新协议请求状态。
            match_response(
                response_type=msg['type'],
                request_id=request_id,
                approve=metadata.get("approve", False),
                from_agent=msg.get("from", ""),
                to_agent=msg.get("to", "")
            )
    # 返回整批消息供主模型阅读。匹配响应负责更新协议状态，这里没有按匹配结果过滤消息。
    return msgs

def format_team_events(msgs: list[dict]) -> str:
    lines = []
    for msg in msgs:
        metadata = msg.get("metadata", {})
        request_id = metadata.get("request_id")
        suffix = f" request_id={request_id}" if request_id else ""
        lines.append(f"[{msg['type']}{suffix}] {msg['from']}: {msg['content']}")
    return "[Team events]\n" + "\n".join(lines)

def _last_assistant_text(content) -> str:
    for block in content:
        if getattr(block, "type", None) == "text":
            return block.text.strip()
        if isinstance(block, dict) and block.get("type") == "text":
            return str(block.get("text", "")).strip()
    return ""

def current_work_identify(owner: str) -> tuple[int, str | None]:
    with team_lock:
        assignment = teammate_assignments.get(owner)
        task_id = str(assignment["task_id"]) if assignment else None
        return assignment_versions.get(owner, 0), task_id

def _teammate_submit_plan(from_name: str, plan: str) -> str:
    with task_lock:
        assignment = teammate_assignments.get(from_name)
        task_id = str(assignment["task_id"]) if assignment else None
        work_version = assignment_versions.get(from_name, 0)
        with team_lock:
            if plan_gates.get(from_name) == "pending":
                return "A plan is already waiting for review."
            request_id = new_request_id()
            # 提交计划时保存任务和版本的快照，Lead 审批和队友接收决定时都会核对它们。
            pending_requests[request_id] = ProtocolState(
                request_id=request_id,
                type="plan_approval",
                sender=from_name,
                target="lead",
                status="pending",
                payload=plan,
                work_version=work_version,
                task_id=task_id
            )
            # 先登记等待状态再发消息，Lead 收到计划时就能按 request_id 找到请求。
            plan_gates[from_name] = "pending"
            plan_request_ids[from_name] = request_id
            active_teammates[from_name] = "waiting_approval"
    BUS.send(
        from_agent=from_name,
        to_agent="lead",
        content=plan,
        msg_type="plan_approval_request",
        metadata={"request_id": request_id}
    )
    return f"Plan submitted ({request_id}). Wait for Lead's decision."

def _run_teammate_tool(name: str, block, handlers: dict) -> str:
    gate = plan_gates.get(name, "not_required")
    # 计划审批限制 Bash 和文件修改，等待审批期间仍可发送消息或查看任务。
    if block.name in {"bash", "write_file", "edit_file"}:
        if gate != 'approved':
            if gate != "not_required":
                return (f"Blocked: plan status is {gate}. Submit or revise the "
                        "plan and wait for approval before changing the workspace.")
        # 后台队友不直接向终端提问，需要人工确认的操作会收到提示，交由 Lead 处理。
        blocked = check_permission(block, prompt_user=False)
        if blocked:
            return blocked

    handler = handlers.get(block.name)
    if not handler:
        return f"Unknown tool: {block.name}"
    trigger_hooks("PreToolUse", block, skip_permission=True)

    try:
        output = str(handler(**block.input))
    except Exception as e:
        output = f"Error: {type(e).__name__}: {e}"
    trigger_hooks("PostToolUse", block, output)
    return output

# 用于子 Agent 接收主 Agent 的计划审批结果，校验响应是否合法，并更新自身的执行权限。
# run_review_plan() 负责主 Agent 作出审批决定
# apply_plan_response() 负责子 Agent 接收并应用审批决定。
def apply_plan_response(name: str, msg: dict) -> tuple[bool, str]:

    # 获取请求信息和当前任务版本
    metadata = msg.get("metadata", {})
    request_id = metadata.get("request_id", "") # 审批请求id
    work_version, task_id = current_work_identify(name) # work_version: 当前任务分配版本号; task_id：当前任务 ID

    # 校验审批响应
    with team_lock:
        state = pending_requests.get(request_id)
        expected_id = plan_request_ids.get(name)
        valid = (
            msg.get("from") == "lead" # 确保是 Lead 回复当前 Agent
            and msg.get("to") == name
            and request_id == expected_id # 确保是当前正在等待的审批请求
            and state is not None
            and state.type == "plan_approval" # 确保属于计划审批
            and state.sender == name
            and state.target == "lead"
            and state.work_version == work_version # 防止旧任务分配的审批生效
            and state.task_id == task_id # 确保审批的是当前任务
            and state.status in {"approved", "rejected"} # 确保 Lead 已经作出审批决定
            and metadata.get("approve", False) ==(state.status == "approved") # 确保消息中的审批结果与记录一致
        )

        if not valid:
            # 返回值中的布尔值表示回执是否有效。有效回执也可以是拒绝，实际决定保存在 state.status 中。
            return False, "[Ignored plan response: request mismatch]"
        plan_gates[name] = state.status # 将审批状态更新为 approved 或 rejected
        active_teammates[name] = "working" # 将子 Agent 恢复为工作状态
        plan_request_ids.pop(name, None) # 清除当前等待的审批请求 ID
        outcome = state.status
    return True, f"[Plan {outcome}] {msg['content']}"


# 负责校验关闭请求是否合法，校验通过后将子 Agent 的状态更新为 stopping（正在关闭）
def apply_shutdown_request(name: str, msg: dict) -> tuple[bool, str]:
    # 获取关闭请求ID
    request_id = msg.get("metadata", {}).get("request_id", "")
    with team_lock:
        # 查询之前保存的请求记录
        state = pending_requests.get(request_id)
        # 校验关闭请求
        valid = (
            msg.get("from") == "lead"
            and msg.get("to") == name
            and state is not None
            and state.type == "shutdown"
            and state.sender == "lead"
            and state.target == name
            and state.status == "pending"
            and active_teammates.get(name) != "stopping"
        )

        if not valid:
            return False, "[Ignored shutdown request: request mismatch]"
        # 更新Agent状态
        active_teammates[name] = "stopping"
    # 校验成功时第二项是回执要带回的请求 ID，失败时第二项是忽略消息的原因。
    return True, request_id

def _teammate_send_message(from_name: str, to: str, content: str) -> str:
    with team_lock:
        if to != 'lead' and to not in active_teammates:
            return f"Agent '{to}' is not active"

    BUS.send(from_name, to, content)
    return f"Sent to {to}"

IDLE_SCAN_INTERVAL = 2.0

def scan_unclaimed_tasks() -> List[Task]:
    with task_lock:
        ready = []
        for task in list_tasks():
            if (task.status != "pending" or task.owner is not None or not can_start(task.id)):
                continue
            _, error = task_worktree_cwd(task)
            if not error:
                ready.append(task)
        return ready


def resumable_task(owner: str) -> Task | None:
    with task_lock:
        return _owner_in_progress(owner)

# 自动领取任务: 空闲时寻找任务
def claim_next_task(name: str) -> Task | None:
    with task_lock:
        if teammate_assignments.get(name) or _owner_in_progress(name):
            return None
    for task in scan_unclaimed_tasks():
        # 扫描只得到候选项，其他队友可能抢先领取，因此真正领取时还要在锁内重新检查。
        result = claim_task(task.id, owner=name)
        if result.startswith("Claimed "):
            return load_task(task.id)
    return None


# 子Agent执行环境
class TeammateRuntime:
    def __init__(self, name: str, role: str, prompt: str, task_id: str | None, require_plan: bool):
        self.name = name
        self.system = (
            f"You are '{name}', a {role}. Use tools to complete the assigned "
            "Task, then call complete_task and report a concise result. "
            "If the first user message contains [Assigned task], that Task is "
            "already claimed; do not call claim_task for it again. "
            "When asked for a plan, call submit_plan and wait for approval "
            "before bash or file changes. File and shell tools use the Task's "
            "working directory; that directory is not a sandbox. The runtime "
            "delivers your final text to Lead. Use send_message only for "
            "intermediate coordination, and address the coordinator as 'lead'."
        )
        # 每名队友有独立的对话列表。同一队友后续领取新任务时会继续使用这份历史。
        self.messages = [{"role": "user", "content": prompt}]
        if task_id:
            task = load_task(task_id)
            cwd = assignment_cwd(name)
            self.messages[0]["content"] += (
                f"\n\n[Assigned task {task.id}] {task.subject}\n"
                f"{task.description}\nWork directory: {cwd}"
            )
        if require_plan:
            self.messages[0]["content"] += (
                "\n\n[Plan required] Submit a plan and wait for lead approval "
                "before changing files or using bash."
            )
        # 绑定方法和 lambda 固定了队友身份，模型调用工具时无需自行填写消息发送人或任务负责人。
        self.handlers = {
            "bash": self.bash,
            "read_file": self.read,
            "write_file": self.write,
            "edit_file": self.edit,
            "glob": self.glob,
            "send_message": lambda to, content: _teammate_send_message(name, to, content),
            "submit_plan": lambda plan: _teammate_submit_plan(name, plan),
            "list_tasks": run_list_tasks,
            "claim_task": self.claim,
            "complete_task": self.complete,
        }

    def current_cwd(self) -> tuple[Path | None, str | None]:
        # 没有任务也能通过对话和消息协作，使用这组工作区工具之前必须先取得任务绑定。
        if self.name not in teammate_assignments:
            return None, "Error: Claim a Task before using workspace tools."
        try:
            return assignment_cwd(self.name), None
        except (FileNotFoundError, ValueError) as e:
            return None, f"Error: Invalid task assignment: {e}"

    def bash(self, command: str) -> str:
        cwd, error = self.current_cwd()
        return error or run_bash(command, cwd=cwd)

    def read(self, path: str, limit: int | None = None) -> str:
        cwd, error = self.current_cwd()
        return error or run_read(path,limit=limit, cwd=cwd)

    def write(self, path: str, content: str) -> str:
        cwd, error = self.current_cwd()
        return error or run_write(path, content, cwd=cwd)

    def edit(self, path: str, old_text: str, new_text: str) -> str:
        cwd, error = self.current_cwd()
        return error or run_edit(path, old_text, new_text, cwd=cwd)

    def glob(self, pattern: str) -> str:
        cwd, error = self.current_cwd()
        return error or run_glob(pattern, cwd=cwd)

    def claim(self, task_id: str) -> str:
        try:
           return claim_task(task_id, owner=self.name)
        except ValueError as e:
           return f"Error: {e}"
        except FileNotFoundError:
           return f"Error: Task {task_id} not found"

    def complete(self, task_id: str) -> str:
        try:
            return complete_task(task_id, owner=self.name)
        except ValueError as e:
            return f"Error: {e}"
        except FileNotFoundError:
            return f"Error: Task {task_id} not found"


    # handle_index() 的功能是处理子 Agent 收到的消息，根据消息类型决定是关闭自身，还是将消息追加到上下文中。
    def handle_index(self, inbox: list[dict]) -> bool:
        work_messages = []
        for msg in inbox:
            msg_type = msg.get("type", "message")
            # 处理关闭请求
            if msg_type == "shutdown_request":
                accepted, notice = apply_shutdown_request(self.name, msg)
                if not accepted:
                    work_messages.append(notice)
                    continue
                # BUS.send() 只负责发送确认消息，子 Agent 自己负责退出，无需主 Agent 再执行关闭操作。
                BUS.send(
                    self.name,
                    "lead",
                    "Shutdown acknowledged.",
                    "shutdown_response",
                    {"request_id": notice, "approve": True}
                )
                # 返回true, 后续退出循环, finally 清理资源
                return True

            # 处理计划审批结果
            if msg_type == "plan_approval_response":
                _, notice = apply_plan_response(self.name, msg)
                work_messages.append(notice)
                continue

            # 处理提交计划的要求
            if msg_type == "plan_request":
                work_messages.append(f"[Plan required] {msg['content']}")
                continue
            work_messages.append(f"[Message from {msg['from']}] {msg['content']}")

        # 把同批普通消息和审批通知合并为一条输入，交给下一次模型请求一起处理。
        if work_messages:
            self.messages.append({"role": "user", "content": "\n".join(work_messages)})
        return False

    def work(self) -> str:
        # 检查收件箱: 如果是true, 则关闭子Agent
        # 关闭请求只在检查邮箱时生效，正在进行的模型请求或工具调用不会被消息强制中断。
        if self.handle_index(BUS.read_inbox(self.name)):
            return "stop"
        with team_lock:
            # 更新工作状态
            active_teammates[self.name] = "working"
        try:
            response = client.messages.create(
                model=MODEL,
                system=self.system,
                messages=self.messages,
                tools=TEAMMATE_TOOLS,
                max_tokens=8000,
            )
        except Exception as e:
            BUS.send(self.name, "lead", f"{type(e).__name__}: {e}", "error")
            return "stop"
        self.messages.append({"role": "assistant", "content": response.content})
        tool_calls = [
            block for block in response.content if block.type == 'tool_use'
        ]
        if tool_calls:
            results = []
            # 本批工具依次运行，全部结果写回后才回到 run 循环，再次检查邮箱。
            for block in tool_calls:
                output = _run_teammate_tool(self.name, block, self.handlers)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            self.messages.append({"role": "user", "content": results})
            return "continue"

        summary = _last_assistant_text(response.content)
        gate = plan_gates.get(self.name, "not_required")
        # 无工具调用时运行时会自动向 Lead 发送最终文本，等待审批时暂缓发送。
        if gate != "pending" and summary:
            BUS.send(self.name, "lead", summary, "result")
        if gate == "pending":
            with team_lock:
                active_teammates[self.name] = "waiting_approval"
        else:
            # 回复结束并不代表任务已完成。若队友没有调用 complete_task，未完成的任务会退回任务池。
            release_teammate_assignment(self.name)
            with team_lock:
                active_teammates[self.name] = "idle"
            BUS.send(self.name, "lead", "Waiting for more work.", "idle_notification")
        return "idle"

    # wait_for_work() 是子 Agent 的空闲等待方法。当子 Agent 完成当前工作后，通过这个方法等待消息或者主动寻找新任务。
    def wait_for_work(self) -> bool:
        while True:
            # 等待其他 Agent 发送消息
            inbox = BUS.wait_for_messages(self.name, IDLE_SCAN_INTERVAL)
            # 如果收到消息
            if inbox:
                before = len(self.messages) # 记录处理消息前的上下文长度
                # handle_index(): 处理收到的消息
                if self.handle_index(inbox): # 如果收到有效的关闭请求，返回 False，结束子 Agent
                    return False
                if len(self.messages) > before: # 如果上下文增加了新消息，返回 True，继续调用大模型
                    return True
                continue
            # 判断是否正在等待审批
            # 如果当前 Agent 已经提交了执行计划，正在等待 Lead 审批，就继续等待消息，不主动领取其他任务。
            if plan_gates.get(self.name) == "pending":
                continue

            # 尝试恢复之前的任务
            # 检查当前 Agent 是否还有自己持有的 in_progress 任务。
            # 如果存在，就优先恢复该任务。
            task = resumable_task(self.name)
            resuming = task is not None
            if not task:
                # 主动领取新任务
                # 如果没有需要恢复的任务，就扫描共享任务池，尝试领取满足条件的任务
                task = claim_next_task(self.name)
            if not task:
                continue

            # 将任务追加到上下文
            cwd = assignment_cwd(self.name)
            # 新任务以追加消息的方式进入现有上下文，之前任务的对话仍然保留。
            self.messages.append({
                "role": "user",
                "content": (
                    f"[{'Resume' if resuming else 'Auto-claimed'} task "
                    f"{task.id}] {task.subject}\n"
                    f"{task.description}\nWork directory: {cwd}"
                )
            })
            action = "resuming" if resuming else "claimed"
            print(f"    [idle] {self.name} {action} {task.id}: {task.subject}")
            return True

    def run(self):
        try:
            # work 的返回值驱动线程循环。continue 直接进入下一轮，idle 等待新工作，stop 退出。
            state = "continue"
            while state != "stop":
                # 空闲时收到有效关闭请求，wait_for_work 返回 False，跳出循环后同样执行 finally。
                if state == "idle" and not self.wait_for_work():
                    break
                state = self.work()
        except Exception as e:
            try:
                BUS.send(self.name, "lead", f"{type(e).__name__}: {e}", "error")
            except Exception:
                pass
        finally:
            try:
                # 如果子Agent收到关闭的任务, 则会将尚未完成的任务退回任务池
                release_teammate_assignment(self.name)
            except Exception as e:
                try:
                    BUS.send(
                        self.name,
                        "lead",
                        f"Assignment cleanup failed: {type(e).__name__}: {e}",
                        "error"
                    )
                except Exception:
                    pass
            # 删除运行登记后，同名队友可以再次创建。线程会在 run 返回时自然结束。
            with team_lock:
                active_teammates.pop(self.name, None)
                plan_gates.pop(self.name, None)
                plan_request_ids.pop(self.name, None)
                teammate_threads.pop(self.name, None)
            return(f"   [teammate] {self.name} finished")

# 保存 Agent 对应的线程对象
teammate_threads: dict[str, threading.Thread] = {}

# 线程管理: 创建子Agent线程
def spawn_teammate_thread(
    name: str,
    role: str,
    prompt: str,
    task_id: str | None = None,
    require_plan: bool = False
) -> str:
    """
    创建子Agent线程

    Args:
        name: 子Agent名称
        role: 子Agent角色
        prompt: 子 Agent 的初始工作指令
        task_id: 指定需要领取的任务 ID，可选
        require_plan: 是否需要先提交计划并获得审批

    Returns:

    """
    if not is_valid_agent_name(name):
        return "Invalid teammate name: use 1-64 letters, digits, underscores, or dashes"
    if name.lower() in RESERVED_TEAMMATE_NAMES:
        return f"Invalid teammate name: '{name}' is reserved by the runtime"
    with team_lock:
        # casefold(): 用于忽略大小写进行字符串比较
        if any(existing.casefold() == name.casefold() for existing in active_teammates):
            return f"Teammate '{name}' already exists"
        #
        # 在锁内先占用名称，再尝试领取任务，防止同时创建两名同名队友。
        active_teammates[name] = "working"
        plan_gates[name] = "required" if require_plan else "not_required"
        assignment_versions[name] = 0

    # 传入 ID 表示领取已经存在的任务，省略时直接按 prompt 开始，不会自动创建任务文件。
    if task_id:
        try:
            # 领取初始任务
            claimed = claim_task(task_id, owner=name)
        except (FileNotFoundError, ValueError) as e:
            claimed = f"Error: {e}"
        if not claimed.startswith("Claimed "):
            # 初始任务领取失败时撤销刚才的队友登记，此时后台线程尚未启动。
            with team_lock:
                active_teammates.pop(name, None)
                plan_gates.pop(name, None)
                assignment_versions.pop(name, None)
            return f"Cannot spawn teammate '{name}': {claimed}"

    # 创建 Agent 运行环境
    runtime = TeammateRuntime(name, role, prompt, task_id, require_plan)
    # 创建后台线程: 线程启动后执行run方法
    # target 接收绑定方法 runtime.run，省略括号让新线程启动后再调用它。
    thread = threading.Thread(target=runtime.run, daemon=True)
    with team_lock:
        # 保存线程
        teammate_threads[name] = thread
    # 启动线程
    thread.start()
    # 这里没有 join 等待，Lead 先拿到启动结果，队友后续通过邮箱交回工作结果。
    print(f"    [teammate] {name} spawned as {role}")
    assigned = f" for {task_id}" if task_id else " without an initial Task"
    return (
        f"Teammate '{name}' spawned as {role}{assigned}. "
        "End this turn; the runtime will deliver its events."
    )


def run_spawn_teammate(name: str, role: str, prompt: str,
    task_id: str | None = None, require_plan: bool = False) -> str:
    """
    主 Agent 创建子 Agent 的工具入口

    Args:
        name: 子Agent名称
        role: 子Agent角色
        prompt: 子 Agent 的初始工作指令
        task_id: 指定需要领取的任务 ID，可选
        require_plan: 是否需要先提交计划并获得审批

    Returns:

    """
    return spawn_teammate_thread(name, role, prompt, task_id, require_plan)

def run_list_teammates() -> str:
    with team_lock:
        if not active_teammates:
            return "No active teammates."
        return "\n".join(
            f"{name}: {status}"
            for name, status in sorted(active_teammates.items())
        )

def run_send_message(to: str, content: str) -> str:
    if to not in active_teammates:
        return f"Teammate '{to}' is not active"
    BUS.send("lead", to, content)
    return f"Sent to {to}"

def run_request_shutdown(teammate: str) -> str:
    if teammate not in active_teammates:
        return f"Teammate '{teammate}' is not active"
    with team_lock:
        request_id = new_request_id()
        # 先登记 pending 请求再发出关闭通知，收到对应回执后由 Lead 消费消息并更新请求状态。
        pending_requests[request_id] = ProtocolState(
            request_id=request_id,
            type="shutdown",
            sender="lead",
            target=teammate,
            status="pending",
            payload="",
        )
    BUS.send(
        "lead",
        teammate,
        "Finish the current step and shut down.",
        "shutdown_request",
        {"request_id": request_id})
    return f"Shutdown requested from {teammate}({request_id})"


def run_request_plan(teammate: str, task: str) -> str:
    if teammate not in active_teammates:
        return f"Teammate '{teammate}' is not active"
    with team_lock:
        plan_gates[teammate] = "required"
    BUS.send(
        "lead",
        teammate,
        task,
        "plan_request"
    )
    return f"Plan requested from {teammate}"

# run_review_plan() 负责主 Agent 作出审批决定
# apply_plan_response() 负责子 Agent 接收并应用审批决定。
def run_review_plan(request_id: str, approve: bool, feedback: str = "") -> str:
    state = pending_requests.get(request_id)
    if not state:
        return f"Request {request_id} not found"
    work_version, task_id = current_work_identify(state.sender)
    with team_lock:
        state = pending_requests.get(request_id)
        if not state:
            return f"Request {request_id} not found"
        if state.type != "plan_approval":
            return f"Request {request_id} is not a plan"
        if state.status != "pending":
            return f"Request {request_id} already {state.status}"
        # 即使是同名队友发来的计划，只要任务或分配版本变化，旧审批就不能再生效。
        if (state.work_version != work_version or state.task_id != task_id):
            return f"Request {request_id} belongs to an earlier assignment"
        if plan_request_ids.get(state.sender) != request_id:
            return f"Request {request_id} is not the current plan"
        state.status = "approved" if approve else "rejected"
    content = feedback or ("Plan approved." if approve else "Revise the plan and submit it again.")
    # Lead 记录决定后通过邮箱发送回执，队友读取并校验回执后才更新自己的执行权限。
    BUS.send(
        "lead",
        state.sender,
        content,
        "plan_approval_response",
        {"request_id": request_id, "approve": approve}
    )
    return f"Plan {state.status} ({request_id})"


def run_create_worktree(name: str, task_id: str) -> str:
    return create_worktree(name, task_id)

BASE_TOOLS = [
    {
        "name": "bash",
        "description": "Run a shell command.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"}
            },
            "required": ["command"]
        }
    },
    {
        "name": "read_file",
        "description": "Read file contents.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"}
            },
            "required": ["path"]
        }
    },
    {
        "name": "write_file",
        "description": "Write content to a file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["path", "content"]
        }
    },
    {
        "name": "edit_file",
        "description": "Replace exact text once.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"}
            },
            "required": ["path", "old_text", "new_text"]
        }
    },
    {
        "name": "glob",
        "description": "Find files by glob pattern; ** matches recursively.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"}
            },
            "required": ["pattern"]
        }
    },
]

TASK_TOOLS = [
    {
        "name": "create_task",
        "description": "Create a task and return its runtime-generated ID.",
        "input_schema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "description": {"type": "string"}
            },
            "required": ["subject"],
            "additionalProperties": False
        }
    },
    {
        "name": "update_task",
        "description": "Add dependencies using IDs returned by create_task.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "pattern": "^task_[0-9a-f]{8}$"
                },
                "addBlockedBy": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "pattern": "^task_[0-9a-f]{8}$"
                    },
                    "minItems": 1
                }
            },
            "required": ["task_id", "addBlockedBy"],
            "additionalProperties": False
        }
    },
    {
        "name": "list_tasks",
        "description": "List shared tasks.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "get_task",
        "description": "Get one task by ID.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"}
            },
            "required": ["task_id"]
        }
    },
    {
        "name": "claim_task",
        "description": "Claim a ready task.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"}
            },
            "required": ["task_id"]
        }
    },
    {
        "name": "complete_task",
        "description": "Complete an owned task.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"}
            },
            "required": ["task_id"]
        }
    },
]


TEAMMATE_TOOLS = [
    *BASE_TOOLS,
    {"name": "send_message",
     "description": "Send an intermediate message to 'lead' or an active teammate.",
     "input_schema": {"type": "object",
                      "properties": {"to": {"type": "string"},
                                     "content": {"type": "string"}},
                      "required": ["to", "content"]}},
    {"name": "submit_plan",
     "description": "Submit a work plan for Lead approval.",
     "input_schema": {"type": "object",
                      "properties": {"plan": {"type": "string"}},
                      "required": ["plan"]}},
    next(tool for tool in TASK_TOOLS if tool["name"] == "list_tasks"),
    next(tool for tool in TASK_TOOLS if tool["name"] == "claim_task"),
    next(tool for tool in TASK_TOOLS if tool["name"] == "complete_task"),
]

TEAM_TOOLS = [
    {
        "name": "spawn_teammate",
        "description": "Spawn a persistent teammate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "pattern": "^[A-Za-z0-9_-]{1,64}$"
                },
                "role": {"type": "string"},
                "prompt": {"type": "string"},
                "task_id": {
                    "type": "string",
                    "pattern": "^task_[0-9a-f]{8}$"
                },
                "require_plan": {"type": "boolean"}
            },
            "required": ["name", "role", "prompt"]
        }
    },
    {
        "name": "list_teammates",
        "description": "List active teammates.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "send_message",
        "description": "Message a teammate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["to", "content"]
        }
    },
    {
        "name": "request_shutdown",
        "description": "Ask a teammate to shut down.",
        "input_schema": {
            "type": "object",
            "properties": {
                "teammate": {"type": "string"}
            },
            "required": ["teammate"]
        }
    },
    {
        "name": "request_plan",
        "description": "Require a teammate plan before workspace changes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "teammate": {"type": "string"},
                "task": {"type": "string"}
            },
            "required": ["teammate", "task"]
        }
    },
    {
        "name": "review_plan",
        "description": "Approve or reject a plan.",
        "input_schema": {
            "type": "object",
            "properties": {
                "request_id": {"type": "string"},
                "approve": {"type": "boolean"},
                "feedback": {"type": "string"}
            },
            "required": ["request_id", "approve"]
        }
    },
    {
        "name": "create_worktree",
        "description": "Create and bind a task worktree.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "pattern": "^(?!.*\\.\\.)[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
                    "maxLength": 64
                },
                "task_id": {"type": "string"}
            },
            "required": ["name", "task_id"],
            "additionalProperties": False
        }
    },
]

TOOLS = [*BASE_TOOLS, *TASK_TOOLS, *TEAM_TOOLS]

TOOL_HANDLERS = {
    "bash": run_agent_bash,
    "read_file": run_agent_read,
    "write_file": run_agent_write,
    "edit_file": run_agent_edit,
    "glob": run_agent_glob,

    # 任务管理工具（Task）
    # 创建任务，初始状态为 pending
    "create_task": run_create_task,
    # 添加任务之间的依赖关系
    "update_task": run_update_task,
    # 查询所有任务及其状态
    "list_tasks": run_list_tasks,
    # 根据任务 ID 查询任务详情
    "get_task": run_get_task,
    # 领取任务，状态变为 in_progress
    "claim_task": run_claim_task,
    # 完成任务，状态变为 completed
    "complete_task": run_complete_task,

    # 团队管理工具（Agent Team）
    # 创建子 Agent 并启动独立线程
    "spawn_teammate": run_spawn_teammate,
    # 查询当前存活的子 Agent 及其状态
    "list_teammates": run_list_teammates,
    # 向指定子 Agent 发送消息
    "send_message": run_send_message,
    # 请求指定子 Agent 关闭
    "request_shutdown": run_request_shutdown,
    # 要求子 Agent 提交执行计划
    "request_plan": run_request_plan,
    # 审批子 Agent 提交的计划，批准或拒绝
    "review_plan": run_review_plan,

    # 工作目录管理工具（Worktree）
    # 为指定任务创建独立的 Git 工作目录，减少并发开发时的文件冲突
    "create_worktree": run_create_worktree,
}


HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}

def register_hooks(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args, skip_permission: bool = False):
    for callback in HOOKS[event]:
        if skip_permission and callback is permission_hook:
            continue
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

def check_permission(block, prompt_user: bool = True) -> str | None:
    if block.name == 'bash':
        command = block.input.get('command', '')
        for pattern in DENY_LIST:
            if pattern in command:
                return f"Permission denied by deny list: {pattern}"

        if contains_destructive_command(command) or any(kw in command for kw in DESTRUCTIVE):
            if not prompt_user:
                return "Permission required: ask Lead to run this command."
            print(f"\n[permission] {block.name}({block.input})")
            if input("Allow? [y/N] ").strip().lower() not in {"y", "yes"}:
                return "Permission denied by user"

    if block.name in ('read_file', 'write_file', 'edit_file'):
        path = block.input.get('path', '')
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR.resolve()):
            if not prompt_user:
                return "Permission required: path is outside the workspace."
            print(f"\n[permission] {block.name}({block.input})")
            if input("Allow? [y/N] ").strip().lower() not in {"y", "yes"}:
                return "Permission denied by user"
    return None

def permission_hook(block):
    return check_permission(block, prompt_user=True)

def log_hook(block):
    args_preview = str(list(block.input.values())[:2])[:60]
    print(f" [HOOK] {block.name}({args_preview})")
    return None


def large_output_hook(block, output):
    if len(str(output)) > 100000:
        print(f" [HOOK] Large output from {block.name}: {len(str(output))} chars")
    return None

def context_hook(query: str):
    print(f" [HOOK] UserPromptSubmit: working in {WORKDIR}")
    return None


def summary_hook(messages: list):
    tool_count = sum(1 for m in messages
        for b in (m.get("content") if isinstance(m.get("content"), list) else [])
        if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"[HOOK] Stop: session used {tool_count} tool calls")
    return None

register_hooks("UserPromptSubmit", context_hook)
register_hooks("PreToolUse", permission_hook)
register_hooks("PreToolUse", log_hook)
register_hooks("PostToolUse", large_output_hook)
register_hooks("Stop", summary_hook)


def execute_tool(block) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    # 例如模型返回 spawn_teammate 时，这里取到 run_spawn_teammate，再用模型提供的参数启动队友。
    handler = TOOL_HANDLERS.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
    except Exception as e:
        output = f"Error: {type(e).__name__}: {e}"
    trigger_hooks("PostToolUse", block, output)
    return str(output)

# 主Agent: 主 Agent 的执行循环
def agent_loop(messages: list):
    while True:
        try:
            response = client.messages.create(
                model=MODEL,
                system=SYSTEM,
                messages=messages,
                tools=TOOLS,
                max_tokens=8000
            )
        except Exception as e:
            messages.append({
                "role": "assistant",
                "content": [{
                    "type": "text",
                    "text": f"[Error] {type(e).__name__}: {e}"
                }]
            })
            # 释放主Agent当前持有的任务
            # 清除当前绑定关系，如果任务尚未完成，则退回任务池。
            release_teammate_assignment("agent")
            trigger_hooks("Stop", messages)
            return

        messages.append({"role": "assistant", "content": response.content})
        tool_calls = [
            block for block in response.content if block.type == 'tool_use'
        ]
        # 结束本轮 Lead 对话后回到事件监听，已经启动的队友线程可以继续运行。
        if not tool_calls:
            # 解除绑定: 只有任务已经完成，才解除绑定。
            release_completed_assignment("agent")
            trigger_hooks("Stop", messages)
            return

        results = []
        for block in tool_calls:
            print(f"> {block.name}")
            # 本轮只同步等待工具函数返回。创建队友工具返回的是启动状态，最终结果会在后续轮次送达。
            output = execute_tool(block)
            print(output[:300])
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
        messages.append({"role": "user", "content": results})


def print_last_assistant_message(history: list):
    # print_last_assistant_message() 的功能比较简单，
    # 从主 Agent 的历史消息 history 中获取最后一条消息，提取其中所有文本类型的内容，并打印到控制台。
    if not history:
        return
    # SDK 的正常回复使用对象属性，模型调用异常时上面构造的错误消息使用字典键。
    for block in history[-1].get("content", []):
        if getattr(block, "type", None) == "text":
            print(block.text)
        elif isinstance(block, dict) and block.get("type") == "text":
            print(block.get("text", ""))

# 事件监听: 监听用户输入和队友消息
def wait_for_cli_event() -> tuple[str, str | None]:
    """
    事件监听: 监听用户输入和队友消息

    Returns:
        第一个返回值表示事件类型，第二个返回值表示事件携带的数据。

        kind	payload	        含义
        wake	None	        子 Agent 有新消息，交给外层读取
        user	用户输入的字符串	已经读取用户输入
        quit	None	        标准输入流已关闭，通知外层退出
    """
    prompt_visible = False
    while True:
        # ① 检查主Agent的邮箱是否有未读消息
        if BUS.peek("lead"):
            if prompt_visible:
                print()
            # wake 只通知外层读取收件箱，此处没有消费消息，多名队友的消息可以一起处理。
            return "wake", None
        # ② 打印用户输入提示，只打印一次
        if not prompt_visible:
            print("s13 >> ", end="", flush=True)
            prompt_visible = True
        # ③ 监听用户输入，最多等待0.25秒
        # 超时后 readable 为空，循环会重新检查邮箱，避免一直阻塞在键盘输入上。
        readable, _, _ = select.select([sys.stdin], [], [], 0.25)
        # ④ 如果用户输入了内容
        if readable:
            line = sys.stdin.readline()
            if line == "":
                return "quit", None
            return "user", line.rstrip("\n")

if __name__ == "__main__":
    print("s13: agent teams")
    print("Enter a question, press Enter to send. Type q to quit.\n")
    history = []

    # had_teammates：记录主循环之前是否观察到过活跃的子 Agent，用于判断所有队友是否已经退出。
    had_teammates = False

    while True:
        # 事件监听: 监听用户输入和队友消息
        kind, payload = wait_for_cli_event()
        if kind == "quit":
            break
        if kind == "user":
            # 如果是用户输入, 将用户输入追加在history中
            if payload is None:
                break
            if not payload.strip():
                continue
            if payload.strip().lower() in {"q", "exit"}:
                break
            trigger_hooks("UserPromptSubmit", payload)
            history.append({"role": "user", "content": payload})
        else:
            # 如果是子Agent有新消息
            inbox = consume_lead_inbox()
            if not inbox:
                continue
            # 把团队事件合并为一条 user 消息，Lead 能结合已有对话继续推理，无需用户再次输入。
            history.append({"role": "user", "content": format_team_events(inbox)})
            print(f"[wake: {len(inbox)} team event(s) -> new turn]")

        agent_loop(history)
        print_last_assistant_message(history)

        # 之前见过活跃队友、现在全部退出且没有未读消息时才打印一次，随后清除标记。
        if active_teammates:
            had_teammates = True
        elif had_teammates and not BUS.peek("lead"):
            print("[all teammates shut down]")
            had_teammates = False
        print()
