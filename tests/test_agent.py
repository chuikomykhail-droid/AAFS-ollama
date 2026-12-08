"""The agent loop, memory and retrieval with a scripted model and a fake AAFS: no Ollama, no GPU needed."""
import json

import pytest

from aafs_agent.agent import Agent
from aafs_agent.llm import Reply, ToolCall
from aafs_agent.store import Store, chunk_markdown
from aafs_agent.tools import Toolbox, translit


class ScriptedModel:
    """Returns the prepared replies in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools):
        self.seen.append(messages)
        return self.replies.pop(0)


def call(name, **args):
    return Reply({'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': name, 'arguments': args}}]},
                 '', [ToolCall(name, args)])


def say(text):
    return Reply({'role': 'assistant', 'content': text}, text)


class FakeAAFS:
    def find_unit(self, query):
        return [{'unit_id': 'U041', 'unit': 'Koriukivskyi raion', 'oblast': 'Chernihivska oblast'}]

    def forecast(self, unit_id, at, horizon):
        if not at.startswith('2026'):
            raise ValueError('the moment must be in [2025-11-28 00:00, 2026-09-07 03:00)')
        return {'unit_id': unit_id, 'status': 'quiet', 'p_alert_starts': 0.645, 'p_baseline_same_raion_same_hour_of_day': 0.674}


class FakeEmbed:
    """Bag of letters: enough to make retrieval deterministic in a test."""

    def _v(self, t):
        return [t.lower().count(c) + 0.01 for c in 'abcdefghijklmnopqrstuvwxyz']

    def documents(self, texts):
        return [self._v(t) for t in texts]

    def query(self, t):
        return self._v(t)


@pytest.fixture
def store():
    return Store(':memory:')


def make(store, *replies):
    model = ScriptedModel(*replies)
    return Agent(model, Toolbox(FakeAAFS(), store, FakeEmbed()), store), model


def test_tool_results_go_back_to_the_model(store):
    agent, model = make(store, call('find_unit', query='Корюківський'),
                        call('forecast', unit_id='U041', at='2026-08-27 01:00', horizon=3), say('64.5%'))
    ans = agent.ask('Яка ймовірність тривоги в Корюківському районі 27.08 о 01:00?')
    assert ans.text == '64.5%'
    assert [s.tool for s in ans.steps] == ['find_unit', 'forecast']
    last = model.seen[-1]
    assert last[-1]['role'] == 'tool' and json.loads(last[-1]['content'])['p_alert_starts'] == 0.645


def test_errors_are_returned_to_the_model_not_raised(store):
    agent, _ = make(store, call('forecast', unit_id='U041', at='2024-01-01 00:00', horizon=3),
                    call('no_such_tool'), call('forecast', unit_id='U041'), say('ok'))
    steps = agent.ask('?').steps
    assert 'must be in' in steps[0].result
    assert 'unknown tool' in steps[1].result
    assert 'bad arguments' in steps[2].result


def test_memory_persists_into_the_next_conversation(store):
    agent, _ = make(store, call('remember', fact='Home raion: Koriukivskyi, U041'), say('Saved.'))
    agent.ask('Я живу в Корюківському районі')
    fresh, model = make(store, say('hi'))           # a new conversation with the same store
    fresh.ask('hi')
    assert 'Home raion: Koriukivskyi, U041' in model.seen[0][0]['content']
    assert store.remember('Home raion: Koriukivskyi, U041') is False     # no duplicates


def test_search_docs_returns_the_relevant_chunk(store):
    md = '## Leakage\nzzzz leakage checks run on every pipeline run\n\n## Maps\nraion maps aaaa'
    rows = chunk_markdown(md, 'README.md')
    store.replace_chunks(rows, FakeEmbed().documents([t for _, _, t in rows]))
    agent, _ = make(store, call('search_docs', query='zzzz leakage'), say('...'))
    hits = json.loads(agent.ask('how is leakage checked?').steps[0].result)
    assert hits[0]['heading'] == 'Leakage'


def test_loop_stops_after_max_steps(store):
    agent, _ = make(store, *[call('find_unit', query='x')] * 8)
    assert 'stopped after 8' in agent.ask('?').text


def test_chunking_splits_long_sections():
    md = '## A\n' + '\n\n'.join(['word ' * 100] * 10)
    rows = chunk_markdown(md, 'x.md', max_chars=1500)
    assert len(rows) > 1 and all(len(t) <= 1600 for _, _, t in rows) and rows[0][1] == 'A'
    table = '## T\n' + '\n'.join(f'| row {i} | value |' for i in range(500))    # no blank lines at all
    assert all(len(t) <= 1500 for _, _, t in chunk_markdown(table, 'x.md'))


def test_translit_matches_aafs_names():
    assert translit('Корюківський') == 'koriukivskyi'
    assert translit('Київ') == 'kyiv'
    assert translit('Ямпільський') == 'yampilskyi'
