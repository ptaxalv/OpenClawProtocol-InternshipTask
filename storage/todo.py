import json
from datetime import datetime
from pathlib import Path

TODO_FILE = Path("data/todos.json")


def _load() -> list[dict]:
    if not TODO_FILE.exists():
        return []
    return json.loads(TODO_FILE.read_text(encoding="utf-8"))


def _save(todos: list[dict]) -> None:
    TODO_FILE.parent.mkdir(exist_ok=True)
    TODO_FILE.write_text(json.dumps(todos, ensure_ascii=False, indent=2), encoding="utf-8")


def list_todos(status: str | None = None) -> list[dict]:
    todos = _load()
    if status:
        todos = [t for t in todos if t["status"] == status]
    return todos


def add_todo(title: str) -> dict:
    todos = _load()
    new_id = max((t["id"] for t in todos), default=0) + 1
    item = {"id": new_id, "title": title, "status": "open",
            "created_at": datetime.now().isoformat(timespec="seconds")}
    todos.append(item)
    _save(todos)
    return item


def complete_todo(todo_id: int) -> dict | None:
    todos = _load()
    for t in todos:
        if t["id"] == todo_id:
            t["status"] = "done"
            _save(todos)
            return t
    return None
