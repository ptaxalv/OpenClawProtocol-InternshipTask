import ollama
from storage import todo


def pick_task(suggested_ids: set[int]) -> dict | None:
    for t in todo.list_todos("open"):
        if t["id"] not in suggested_ids:
            return t
    return None


def compose_message(model: str, persona_prompt: str, task: dict) -> str:
    instruction = (
        f'There is an unfinished task in the to-do list: "{task["title"]}".\n'
        "Write ONE short message (1-2 sentences) to the user: remind about this task "
        "and ask if you should do it now. Stay in character. Output only the message."
    )
    try:
        r = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": persona_prompt},
                {"role": "user", "content": instruction},
            ],
            options={"temperature": 0.7, "num_ctx": 2048},
        )
        text = r.message.content.strip()
    except Exception:
        text = ""
    # fallback
    return text or f'I see we still have "{task["title"]}" open. Shall I do it now?'