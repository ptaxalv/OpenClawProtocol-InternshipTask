import re
from ddgs import DDGS
from storage import memory, todo

SEARCH_BACKENDS = ["bing", "google", "wikipedia"]


def _format_todos(items: list[dict]) -> str:
    return "\n".join(f"#{t['id']} {t['title']}" for t in items) or "(none)"


def _clean_title(title: str) -> str:
    title = re.sub(r"\(?#\d+\)?", "", title)
    return title.strip(" \"'.")


# ---------- web search ----------
def web_search(query: str) -> str:
    query = query.strip()
    if not query:
        return "Error: empty search query."

    errors = []
    for backend in SEARCH_BACKENDS:
        try:
            results = DDGS(timeout=15).text(query, max_results=10, backend=backend)
        except Exception as e:
            errors.append(f"{backend}: {e}")
            continue
        if results:
            lines = [f"- {r.get('title', '')}: {r.get('body', '')} ({r.get('href', '')})" for r in results]
            return "\n".join(lines)[:1500]
        errors.append(f"{backend}: no results")

    return "Search failed. " + " | ".join(errors)[:500]


# ---------- to-do ----------
def todo_add(title: str) -> str:
    title = _clean_title(title)
    if not title:
        return "Error: task title is empty."
    item = todo.add_todo(title)
    return f"Added task #{item['id']}: {item['title']}"


def todo_list(_: str = "") -> str:
    open_todos = todo.list_todos("open")
    done_count = len(todo.list_todos("done"))
    return f"Open tasks:\n{_format_todos(open_todos)}\nCompleted tasks: {done_count}"


def _complete_one(ref: str, open_todos: list[dict]) -> str:
    ref = ref.strip().lstrip("#")
    match = None
    if ref.isdigit():  # id
        match = next((t for t in open_todos if t["id"] == int(ref)), None)
    if match is None and ref:  # name
        low = ref.lower()
        match = next((t for t in open_todos
                      if low in t["title"].lower() or t["title"].lower() in low), None)
    if match is None:
        return f"No open task matches '{ref}'."
    todo.complete_todo(match["id"])
    memory.save(f"Completed task: {match['title']}", "task_done")
    open_todos.remove(match)
    return f"Marked task #{match['id']} as done: {match['title']}"


def todo_complete(ref: str) -> str:
    open_todos = todo.list_todos("open")
    if not open_todos:
        return "There are no open tasks."
    refs = [r for r in re.split(r",|;|\band\b|\bi\b|\bta\b", ref) if r.strip()]  # "#4, #5" → ["#4", "#5"]
    if not refs:
        return f"Which task? Open tasks:\n{_format_todos(open_todos)}"
    results = [_complete_one(r, open_todos) for r in refs]
    if all(r.startswith("No open task") for r in results):
        results.append(f"Open tasks:\n{_format_todos(open_todos)}")
    return "\n".join(results)


# ---------- memory ----------
def save_memory(text: str) -> str:
    return memory.save(text, "fact")

TOOLS = {
    "web_search": (web_search, "Search the internet for fresh info. Input: short English query."),
    "todo_add": (todo_add, "Add a task to the to-do list. Input: task title."),
    "todo_list": (todo_list, "Show the to-do list. Input: empty string."),
    "todo_complete": (todo_complete, "Mark task(s) as done. Input: task id or title; several ids separated by commas."),
    "save_memory": (save_memory, "Save an important fact about the user (preferences, plans, personal info). Input: the fact as one short sentence."),
}