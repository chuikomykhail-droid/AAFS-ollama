"""The tools the model may call, with their JSON schemas, and the bridge to the AAFS forecaster.

AAFS is imported as a library from the folder in AAFS_ROOT (default: ../AAFS next to this repository).
Its forecaster is a replay: it answers for any hour from 2025-11-28 to 2026-09-07 (Kyiv time), fitting
LightGBM only on rows whose labels were known at that hour. One fit takes 10-20 s, so results are cached
per (hour, horizon).
"""
import difflib
import importlib.util
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from .store import Store

AAFS_ROOT = Path(os.environ.get('AAFS_ROOT', Path(__file__).resolve().parents[2] / 'AAFS'))

# --- Ukrainian / Russian -> Latin, close to the official Ukrainian transliteration used in AAFS unit names
_TR = {'а': 'a', 'б': 'b', 'в': 'v', 'г': 'h', 'ґ': 'g', 'д': 'd', 'е': 'e', 'є': 'ie', 'ж': 'zh', 'з': 'z',
       'и': 'y', 'і': 'i', 'ї': 'i', 'й': 'i', 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o', 'п': 'p',
       'р': 'r', 'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'kh', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh',
       'щ': 'shch', 'ь': '', 'ю': 'iu', 'я': 'ia', "'": '', '’': '', 'ы': 'y', 'э': 'e', 'ё': 'io', 'ъ': ''}
_TR_START = {'є': 'ye', 'ї': 'yi', 'й': 'y', 'ю': 'yu', 'я': 'ya'}


def translit(text: str) -> str:
    out = []
    for word in text.lower().split():
        out.append(''.join(_TR_START.get(c, _TR.get(c, c)) if i == 0 else _TR.get(c, c) for i, c in enumerate(word)))
    return ' '.join(out)


def _key(text: str) -> str:
    """First word, Latin, letters only: 'Корюківський район' -> 'koriukivskyi'."""
    words = re.sub(r'[^a-z ]', '', translit(text)).split()
    return words[0] if words else ''


class AAFS:
    """Lazy bridge: units load in a second; the forecaster (about 30 s) only on the first forecast."""

    def __init__(self, root: Path = AAFS_ROOT):
        self.root = root
        if not (root / 'src' / 'alerts').is_dir():
            raise FileNotFoundError(f'AAFS not found in {root}: set AAFS_ROOT')
        sys.path.insert(0, str(root / 'src'))
        from alerts.config import load_config
        from alerts import store
        self.cfg = load_config()
        u = store.load_units(self.cfg)
        self.units = u[u['role'] == 'target']
        self._fc = None

    def find_unit(self, query: str, limit: int = 5) -> list[dict]:
        q = _key(query)
        scored = {}
        for r in self.units.itertuples():
            s = max(difflib.SequenceMatcher(None, q, _key(r.raion)).ratio(),
                    difflib.SequenceMatcher(None, q, _key(r.oblast)).ratio() * 0.9)
            if s > scored.get(r.unit_id, (0,))[0]:
                scored[r.unit_id] = (s, r.unit_name, r.oblast)
        best = sorted(scored.items(), key=lambda kv: -kv[1][0])[:limit]
        return [{'unit_id': uid, 'unit': name, 'oblast': obl, 'match': round(s, 2)}
                for uid, (s, name, obl) in best if s >= 0.5]

    @property
    def forecaster(self):
        if self._fc is None:
            spec = importlib.util.spec_from_file_location('aafs_forecast_cli', self.root / 'scripts' / 'forecast.py')
            cli = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cli)
            from alerts.forecast import Forecaster
            self._fc = Forecaster(self.cfg, cli.model_frame(self.cfg, rebuild=False))  # features cached by AAFS
        return self._fc

    @lru_cache(maxsize=64)
    def _table(self, at: str, h: int):
        return self.forecaster.at(at, h=h)

    def forecast(self, unit_id: str, at: str, horizon: int = 3) -> dict:
        res = self._table(at, int(horizon))
        tab = res.table
        row = tab[tab['unit_id'] == unit_id]
        if row.empty:
            return {'error': f'unknown unit_id {unit_id!r}; call find_unit first'}
        r = row.iloc[0]
        quiet = res.quiet.reset_index(drop=True)
        out = {'unit_id': unit_id, 'unit': r['unit'], 'oblast': r['oblast'],
               'moment_kyiv': res.moment.tz_convert('Europe/Kyiv').strftime('%Y-%m-%d %H:%M'),
               'horizon_h': res.h, 'status': r['status']}
        if r['status'] == 'quiet':
            out |= {'p_alert_starts': round(float(r['p']), 3),
                    'p_baseline_same_raion_same_hour_of_day': round(float(r['p_b1']), 3),
                    'rank_among_quiet_units': f"{int(quiet.index[quiet['unit_id'] == unit_id][0]) + 1} of {len(quiet)}"}
        elif r['status'] == 'under_alert':
            out['note'] = ('an alert was already on in this unit at this hour; AAFS forecasts only the start of a new '
                           'alert in quiet units, so there is no probability here')
        else:
            out['note'] = 'no forecast at this hour (a short pause between alerts or a data gap)'
        if res.outcome_known:
            started = r['alert_started']
            out['what_happened'] = ('no alert started in the window' if started != started else
                                    f"alert started at {started.tz_convert('Europe/Kyiv'):%Y-%m-%d %H:%M} Kyiv")
        return out

    def top_units(self, at: str, horizon: int = 3, n: int = 5) -> dict:
        res = self._table(at, int(horizon))
        q = res.quiet.head(int(n))
        return {'moment_kyiv': res.moment.tz_convert('Europe/Kyiv').strftime('%Y-%m-%d %H:%M'), 'horizon_h': res.h,
                'under_alert_now': int((res.table['status'] == 'under_alert').sum()),
                'most_likely': [{'unit_id': r.unit_id, 'unit': r.unit, 'oblast': r.oblast,
                                 'p_alert_starts': round(float(r.p), 3)} for r in q.itertuples()]}


TOOLS = [
    {'type': 'function', 'function': {
        'name': 'find_unit',
        'description': 'Find forecast units (raions of Ukraine) by name, in Ukrainian, Russian or English. '
                       'Returns unit_id values for the other tools.',
        'parameters': {'type': 'object', 'properties': {'query': {'type': 'string', 'description': 'raion or city name'}},
                       'required': ['query']}}},
    {'type': 'function', 'function': {
        'name': 'forecast',
        'description': 'Probability that an air-raid alert starts in one unit within the horizon after the given '
                       'hour, from the AAFS LightGBM model, with the baseline and what actually happened.',
        'parameters': {'type': 'object', 'properties': {
            'unit_id': {'type': 'string', 'description': 'e.g. U041, from find_unit'},
            'at': {'type': 'string', 'description': 'Kyiv time "YYYY-MM-DD HH:MM", 2025-11-28 to 2026-09-06'},
            'horizon': {'type': 'integer', 'enum': [1, 3, 6], 'description': 'hours ahead'}},
            'required': ['unit_id', 'at', 'horizon']}}},
    {'type': 'function', 'function': {
        'name': 'top_units',
        'description': 'The units where an alert is most likely to start within the horizon after the given hour.',
        'parameters': {'type': 'object', 'properties': {
            'at': {'type': 'string', 'description': 'Kyiv time "YYYY-MM-DD HH:MM"'},
            'horizon': {'type': 'integer', 'enum': [1, 3, 6]},
            'n': {'type': 'integer', 'description': 'how many, default 5'}},
            'required': ['at', 'horizon']}}},
    {'type': 'function', 'function': {
        'name': 'search_docs',
        'description': 'Search the AAFS README and decision log (how the model works, data, metrics, '
                       'limitations, design decisions D00-D23). Returns the most relevant passages.',
        'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']}}},
    {'type': 'function', 'function': {
        'name': 'remember',
        'description': 'Save a short lasting fact about the user (e.g. their home raion with its unit_id, '
                       'preferred horizon or language). Saved facts are shown to you in every future conversation.',
        'parameters': {'type': 'object', 'properties': {'fact': {'type': 'string'}}, 'required': ['fact']}}},
]


class Toolbox:
    def __init__(self, aafs, store: Store, embedder):
        self.aafs, self.store, self.embedder = aafs, store, embedder

    def call(self, name: str, args: dict) -> str:
        """Run one tool; errors go back to the model as text so it can correct itself."""
        try:
            if name == 'find_unit':
                out = self.aafs.find_unit(args['query']) or {'error': 'no unit matches; try another spelling'}
            elif name == 'forecast':
                out = self.aafs.forecast(args['unit_id'], args['at'], int(args.get('horizon', 3)))
            elif name == 'top_units':
                out = self.aafs.top_units(args['at'], int(args.get('horizon', 3)), int(args.get('n', 5)))
            elif name == 'search_docs':
                out = [{**hit, 'text': hit['text'][:1200]} for hit in
                       self.store.search(self.embedder.query(args['query']), k=3)] or {'error': 'index is empty'}
            elif name == 'remember':
                out = {'saved': self.store.remember(args['fact'])}
            else:
                out = {'error': f'unknown tool {name!r}'}
        except (KeyError, TypeError) as e:
            out = {'error': f'bad arguments for {name}: {e!r}'}
        except ValueError as e:
            out = {'error': str(e)}
        return json.dumps(out, ensure_ascii=False)
