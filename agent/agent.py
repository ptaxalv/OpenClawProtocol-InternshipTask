import re
from typing import Literal

import ollama
from pydantic import BaseModel, ValidationError, model_validator

from agent.tools import TOOLS
from storage import memory, todo

MAX_STEPS = 5


ADD_INTENT = (
    "add", "create", "new task", "remind", "need to", "have to", "later", "todo", "to-do",
    "додай", "додати", "створи", "нагадай", "запиши", "треба", "потрібно", "потім", "пізніше",
)
PLACEHOLDER = re.compile(r"<[^<>]{3,}>")  # "<short reply in persona style>"


class AgentStep(BaseModel):
    thought: str
    action: Literal["web_search", "todo_add", "todo_list", "todo_complete", "save_memory", "final_answer"]
    action_input: str

    @model_validator(mode="after")
    def no_placeholders(self):
        if PLACEHOLDER.search(self.action_input):
            raise ValueError("action_input contains a template placeholder like <...>. Write the real text.")
        if self.action == "final_answer" and not self.action_input.strip():
            raise ValueError("final_answer must not be empty.")
        return self


RULES = """
## How you work
On EVERY step reply with ONE JSON object:
{{"thought": "your reasoning", "action": "<tool name or final_answer>", "action_input": "<string>"}}

Tools:
{tools}
- final_answer: your reply to the user. Input: the message text, in your persona's style.

Rules:
- If you can answer without tools, use final_answer right away.
- web_search: only for fresh or unknown facts. Use a short English query of 2-6 keywords.
- After web_search, answer the user's question using the results and include the most relevant link.
- todo_add: only if the user asks for a task OR mentions something to do later. NEVER invent tasks.
- todo_complete: only for tasks the user clearly named. If it is unclear which task, ask the user with final_answer.
- If the user agrees to do an open task (e.g. says "yes" to your reminder), do it with tools, then call todo_complete for it.
- save_memory: when the user shares a personal fact, preference or plan. Then answer.
- After an Observation, decide the next step. Never repeat the same tool call.
- Never invent tool results or user intentions.
- Reply in the same language the user writes in.

Current open tasks:
{todos}

The examples below show the FORMAT only. They are not real tasks or real users.
Never copy text in <angle brackets> — write real content instead.

Example A:
User: hello
{{"thought": "Greeting, no tool needed.", "action": "final_answer", "action_input": "<short greeting in persona style>"}}

Example B:
User: add task "<TASK>"
{{"thought": "User explicitly asks to add a task.", "action": "todo_add", "action_input": "<TASK>"}}
Observation: Added task #<N>: <TASK>
{{"thought": "Added, confirm to the user.", "action": "final_answer", "action_input": "<confirmation in persona style>"}}

Example C:
User: mark my tasks as done
{{"thought": "User did not say which tasks. I must ask instead of guessing.", "action": "final_answer", "action_input": "<ask which tasks to close, list the open ones>"}}

Example D:
User: <personal fact about themselves>
{{"thought": "Personal info worth remembering.", "action": "save_memory", "action_input": "<the fact as one short sentence>"}}
Observation: Saved to memory: <fact>
{{"thought": "Saved, now reply.", "action": "final_answer", "action_input": "<short reply in persona style>"}}

Example E:
User: <question that needs fresh info>
{{"thought": "I need fresh info, I will search.", "action": "web_search", "action_input": "<short English query>"}}
Observation: - <title>: <snippet> (<url>)
{{"thought": "The results answer the question. I summarize them and give the link.", "action": "final_answer", "action_input": "<answer based on the results> Source: <url>"}}
"""


def build_rules() -> str:
    tools = "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())
    todos = "\n".join(f"#{t['id']} {t['title']}" for t in todo.list_todos("open")) or "(none)"
    return RULES.format(tools=tools, todos=todos)


def _user_asked_to_add(user_msg: str) -> bool:
    low = user_msg.lower()
    return any(word in low for word in ADD_INTENT)


def _ask(model: str, messages: list[dict]) -> str:
    resp = ollama.chat(
        model=model,
        messages=messages,
        format=AgentStep.model_json_schema(),          # structured output
        options={"temperature": 0.2, "num_ctx": 4096}
    )
    return resp.message.content


def _next_step(model: str, messages: list[dict]):
    """(AgentStep | None, raw_text, error)"""
    attempt_msgs, raw, error = messages, "", ""
    for _ in range(2):
        raw = _ask(model, attempt_msgs)
        try:
            return AgentStep.model_validate_json(raw), raw, ""
        except ValidationError as e:
            error = str(e)
            attempt_msgs = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Invalid reply: {error[:300]}. Reply again with ONE valid JSON object."},
            ]
    return None, raw, error


def run_turn(model: str, persona_prompt: str, history: list[dict], user_msg: str, on_step=None) -> dict:
    # RAG
    memories = memory.search(user_msg, k=3)
    memory_block = "\n".join(f"- {m['text']}" for m in memories) or "(nothing relevant)"

    system = (
        persona_prompt
        + f"\n\n## What you remember about the user\n{memory_block}\n"
        + build_rules()
    )
    messages = [
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": user_msg},
    ]
    steps, seen = [], set()

    def log(record):
        steps.append(record)
        if on_step:
            on_step(record)

    def result(answer):
        return {"answer": answer, "steps": steps, "context": messages, "memories": memories}

    for _ in range(MAX_STEPS):
        step, raw, error = _next_step(model, messages)

        if step is None:  # fallback
            log({"thought": "", "action": "final_answer", "input": raw, "parse_ok": False, "error": error})
            return result("Sorry, I got confused. Try rephrasing.")

        record = {"thought": step.thought, "action": step.action, "input": step.action_input,
                  "raw": raw, "parse_ok": True}

        if step.action == "final_answer":
            log(record)
            return result(step.action_input)

        key = (step.action, step.action_input.strip().lower())
        if key in seen:
            observation = "You already did exactly this. Use the previous Observation and give final_answer now."
        elif step.action == "todo_add" and not _user_asked_to_add(user_msg):  # guard
            observation = "Blocked: the user did not ask to add a task. Do not add tasks on your own."
        else:
            seen.add(key)
            try:
                observation = TOOLS[step.action][0](step.action_input)
            except Exception as e:
                observation = f"Tool error: {e}"

        record["observation"] = observation
        log(record)
        messages.append({"role": "assistant", "content": raw})
        messages.append({
            "role": "user",
            "content": (
                f"Observation: {observation}\n\n"
                f'(This is a tool result, not a new user message. The user\'s question was: "{user_msg}". '
                "Decide the next step or give final_answer to that question.)"
            ),
        })


    messages.append({"role": "user", "content": "Step limit reached. Give final_answer now based on the observations."})
    step, raw, _ = _next_step(model, messages)
    answer = step.action_input if step and step.action == "final_answer" else "I couldn't finish this, try rephrasing."
    log({"thought": step.thought if step else "", "action": "final_answer", "input": answer, "parse_ok": step is not None})
    return result(answer)