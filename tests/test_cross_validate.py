"""Check leakage barriers and complete held-out coverage in grouped CV."""
import pytest
from waterdetect.cross_validate import fold_plan


def test_nested_event_separation_and_complete_coverage():
    rows = [{'chip_id': f'{event}_{i}', 'event': event}
            for event in ['India'] + [f'E{x}' for x in range(10)] for i in range(3)]
    records, folds = fold_plan(rows, ['India'])
    assert all(r['event'] != 'India' for r in records)
    tested = []
    for fold in folds:
        train, test = set(fold['train_events']), set(fold['test_events'])
        assert not train & test and 'India' not in train | test
        tuned = []
        for inner in fold['inner']:
            fit, tune = set(inner['fit_events']), set(inner['tune_events'])
            assert not fit & tune
            assert fit | tune == train
            tuned.extend(tune)
        assert sorted(tuned) == sorted(train)
        tested.extend(test)
    assert sorted(tested) == [f'E{x}' for x in range(10)]
    assert sum(f['test_tiles'] for f in folds) == len(records)


def test_duplicate_chip_rejected():
    with pytest.raises(ValueError, match='Duplicate'):
        fold_plan([{'chip_id': 'x', 'event': 'A'}] * 2, ['India'])
