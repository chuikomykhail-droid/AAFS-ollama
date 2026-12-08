"""The bridge to the real AAFS repository (skipped if it is not next to this one). No model needed."""
import pytest

from aafs_agent.tools import AAFS_ROOT, AAFS

pytestmark = pytest.mark.skipif(not (AAFS_ROOT / 'src' / 'alerts').is_dir(), reason='AAFS repository not found')


@pytest.fixture(scope='module')
def aafs():
    return AAFS()


@pytest.mark.parametrize('query, unit_id', [('Корюківський', 'U041'), ('Корюковский район', 'U041'),
                                            ('Koriukivskyi raion', 'U041'), ('Київ', 'U051')])
def test_find_unit(aafs, query, unit_id):
    assert aafs.find_unit(query)[0]['unit_id'] == unit_id


@pytest.mark.slow
def test_forecast_matches_the_aafs_cli(aafs):
    # the README of AAFS shows this exact forecast: U041 at 2026-08-27 01:00, h = 3, p = 0.6447
    out = aafs.forecast('U041', '2026-08-27 01:00', 3)
    assert out['status'] == 'quiet' and out['p_alert_starts'] == pytest.approx(0.645, abs=1e-3)
    assert out['what_happened'].startswith('alert started at 2026-08-27 02:02')
