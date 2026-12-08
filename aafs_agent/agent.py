"""The agent loop: ask the model, run the tools it asks for, give it the results, until it answers in text."""
from dataclasses import dataclass, field

from .llm import ChatModel
from .store import Store
from .tools import TOOLS, Toolbox

SYSTEM = """You are a local assistant for AAFS, an air-raid alert forecasting model for the raions of Ukraine.
The forecast is a replay of past hours: data cover 2025-11-28 to 2026-09-06, Kyiv time. There is no live data.
- For a forecast, first get the unit_id with find_unit, then call forecast or top_units. Never invent numbers.
- For questions about how the model works, its data, metrics or limitations, call search_docs and answer from it.
- When the user tells you something lasting about themselves (home raion, preferred horizon), call remember.
- If the user gives no date, use the saved default date if there is one, otherwise ask.
- Answer briefly, in the user's language. Give probabilities as percentages and mention the baseline.

Saved facts about the user:
{facts}"""


@dataclass
class Step:
    tool: str
    args: dict
    result: str


@dataclass
class Answer:
    text: str
    steps: list[Step] = field(default_factory=list)
    tokens: int = 0
    gen_seconds: float = 0.0


class Agent:
    def __init__(self, model: ChatModel, toolbox: Toolbox, store: Store, max_steps: int = 8):
        self.model, self.toolbox, self.store, self.max_steps = model, toolbox, store, max_steps
        self.history: list[dict] = []

    def system_prompt(self) -> str:
        facts = '\n'.join(f'- {f}' for _, f in self.store.facts()) or '(none yet)'
        return SYSTEM.format(facts=facts)

    def ask(self, question: str) -> Answer:
        self.history.append({'role': 'user', 'content': question})
        ans = Answer('')
        for _ in range(self.max_steps):
            # the system prompt is rebuilt every turn, so a fact saved a moment ago is already visible
            reply = self.model.chat([{'role': 'system', 'content': self.system_prompt()}, *self.history], TOOLS)
            ans.tokens += reply.eval_count
            ans.gen_seconds += reply.eval_seconds
            self.history.append(reply.message)
            if not reply.tool_calls:
                ans.text = reply.text.strip()
                return ans
            for call in reply.tool_calls:
                result = self.toolbox.call(call.name, call.arguments)
                ans.steps.append(Step(call.name, call.arguments, result))
                self.history.append({'role': 'tool', 'tool_name': call.name, 'content': result})
        ans.text = f'(stopped after {self.max_steps} model calls without a final answer)'
        return ans
