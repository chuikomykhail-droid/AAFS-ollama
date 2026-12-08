# AAFS-ollama

A local LLM agent over [AAFS](https://github.com/chuikomykhail-droid/AAFS), my air-raid alert forecaster for the
raions of Ukraine. The model runs in [Ollama](https://ollama.com) on the laptop; nothing leaves the machine.

- **Tools:** `find_unit`, `forecast`, `top_units` (call the real AAFS model), `search_docs`, `remember`.
- **RAG:** AAFS README and decision log, 100 chunks, `embeddinggemma:300m`, cosine search in SQLite.
- **Memory:** facts the user states are saved and added to the system prompt of later conversations.
- **Loop:** plain Python over Ollama's `/api/chat` with tool calling, no framework.

```
$ python -m aafs_agent "Яка була ймовірність тривоги в Корюківському районі 27 серпня 2026 о 01:00 на 3 години вперед?"
  -> find_unit({'query': 'Koryukivsky'})
  -> forecast({'unit_id': 'U041', 'at': '2026-08-27 01:00', 'horizon': 3})
Ймовірність тривоги в Корюківському районі 27 серпня 2026 року о 01:00 на 3 години вперед була 64,5%.
Базова ймовірність для цього району та цього години — 67,4%. У цьому періоді тривога відбулася о 02:02 Києва.
```

## Run

Needs Python 3.11+, AAFS cloned next to this folder (or `AAFS_ROOT`) and Ollama.

```
powershell -ExecutionPolicy Bypass -File scripts\setup_ollama.ps1   # portable Ollama + models
pip install -r ..\AAFS\requirements.txt -r requirements.txt
python -m aafs_agent index      # embed the docs
python -m aafs_agent            # chat, or pass a question
python -m pytest                # 12 tests, scripted model, no Ollama needed
```

## Notes

- `qwen3:4b-instruct-2507-q4_K_M` on an RTX 3050 Laptop (4 GB): 27 of 37 layers on the GPU, ~10 tok/s,
  25–60 s per answer.
- Fixed after live runs: the model answered method questions without searching, and invented a probability
  for an hour with no forecast. Now it must search first, and the tool returns a note instead of a number.
- AAFS data end on 7 September 2026, so forecasts are replays of past hours.
