# AAFS-ollama — a local LLM agent over an air-raid alert forecaster

A small agent that answers questions about [AAFS](https://github.com/chuikomykhail-droid/AAFS), my LightGBM model
that forecasts air-raid alerts in the raions of Ukraine. Everything runs on a laptop: the language model and the
embedding model are served by [Ollama](https://ollama.com) on `127.0.0.1`, memory and the document index are a
local SQLite file. No request leaves the machine.

It shows the three parts of an agent on a 4B open model:

- **Tools.** `find_unit` (raion by name in Ukrainian, Russian or English), `forecast` and `top_units` (call the
  real AAFS forecaster), `search_docs`, `remember`.
- **RAG.** The AAFS README and its decision log (`DECISIONS.md`, in Russian) are cut into 100 chunks, embedded
  with `embeddinggemma:300m` and searched by cosine similarity.
- **Memory.** Facts the user states ("I live in Koriukivskyi raion, use a 1-hour horizon") are saved by the model
  through `remember` and put into the system prompt of every later conversation.

The agent loop is a few dozen lines of plain Python on top of Ollama's `/api/chat` with tool calling, without a
framework, so every message sent to the model is visible in [`aafs_agent/agent.py`](aafs_agent/agent.py).

## Example (real runs on 8 December 2026, qwen3 4B on an RTX 3050 Laptop GPU)

```
$ python -m aafs_agent "Яка була ймовірність тривоги в Корюківському районі 27 серпня 2026 о 01:00 на 3 години вперед?"
  -> find_unit({'query': 'Koryukivsky'})                                            [0.0 s]
  -> forecast({'unit_id': 'U041', 'at': '2026-08-27 01:00', 'horizon': 3})          [8.1 s]
Ймовірність тривоги в Корюківському районі 27 серпня 2026 року о 01:00 на 3 години вперед була 64,5%.
Базова ймовірність для цього району та цього години — 67,4%.
У цьому періоді тривога відбулася о 02:02 Києва.
Це було найбільш імовірним подією серед 65 районів, де не було тривоги.
```

The numbers are the ones the AAFS command line prints for that hour (a test checks this). A second run in a new
process, after the user said where they live, needed no raion and no horizon:

```
$ python -m aafs_agent "Я живу в Корюківському районі і мене цікавить горизонт 1 година. Запам'ятай це."
  -> remember({'fact': 'user lives in Koriukivskyi raion (U041), prefers 1-hour horizon'})
$ python -m aafs_agent "Яка ймовірність тривоги у мене 20 серпня 2026 о 14:00?"
  -> forecast({'unit_id': 'U041', 'at': '2026-08-20 14:00', 'horizon': 1})
У Коріюківському районі на 20 серпня 2026 року о 14:00 тривога вже була активна. AAFS не прогнозує початок
нової тривоги в районах, де вона вже була. ...
```

A question about the method goes through `search_docs` and is answered from decisions D18 and D21 of the log.

## Run

Needs Python 3.11+, [AAFS](https://github.com/chuikomykhail-droid/AAFS) cloned next to this folder (or `AAFS_ROOT`)
with its requirements installed, and Ollama.

```
powershell -ExecutionPolicy Bypass -File scripts\setup_ollama.ps1   # portable Ollama + both models, all on D:
pip install -r ..\AAFS\requirements.txt -r requirements.txt
python -m aafs_agent index        # embed the AAFS docs, ~15 s
python -m aafs_agent              # chat; or pass one question as an argument
python -m pytest                  # 12 tests; the agent tests use a scripted model and need no Ollama
```

## Measured on this laptop

RTX 3050 Laptop (4 GB), Ryzen 5 6600H, 16 GB RAM, Ollama 0.40.21, `qwen3:4b-instruct-2507-q4_K_M`, context 6144.

| | |
|---|---|
| layers on the GPU | 27 of 37 (about 3.2 GB of the 4 GB is free; with an 8192 context and an f16 cache only 21 fit) |
| generation | about 10 tokens/s |
| one answer with 1–2 tool calls | 25–60 s, of which 8 s is the AAFS forecaster fitting LightGBM for that hour |

## What went wrong on the way

- **The model answered about the method from its own head.** With the first prompt, "how is leakage prevented?"
  got a fluent answer with no `search_docs` call and nothing from the docs. Fixed by telling the model it knows
  nothing about AAFS and must search first; the same question now cites D18 and D21.
- **It invented numbers when there was no forecast.** In an hour when an alert was already on, AAFS gives no
  probability; the model said "0 %" and made up a baseline of 1.2 %. Fixed in the tool, not only in the prompt:
  the result now carries a `note` saying why there is no number, and the prompt forbids numbers not in a result.
- **A 4B model mixes languages.** Answers are sometimes in English to a Ukrainian question, and raion names come
  half-transliterated ("Вижніtskyi"). Raion lookup does not depend on it: `find_unit` transliterates and matches
  fuzzily on its own.

## Limits

- AAFS is a replay: its data end on 7 September 2026, so the agent answers for past hours only.
- One model, one GPU, no evaluation set: the failures above were found by hand, on a handful of questions.
