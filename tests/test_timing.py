import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import pytest

from wandb_migrate import timing


def records(root):
    return [json.loads(line) for line in (root / 'timings/runs.jsonl').read_text().splitlines()]


def test_phases_accumulate_and_iterator_excludes_consumer_work(monkeypatch, tmp_path):
    clock = [0.0]
    monkeypatch.setattr(timing.time, 'perf_counter', lambda: clock[0])

    def advance(seconds, **kwargs):
        clock[0] += seconds

    def rows():
        advance(2)
        yield 1
        advance(3)
        yield 2

    @timing.profile_run('export')
    def export(run, bundle_root):
        for _ in timing.timed_iter('fetch', rows()):
            timing.timed_call('process', advance, 5, name='forwarded')
        advance(1)
        return 'result'

    assert export(NS(id='r1'), tmp_path) == 'result'
    record = records(tmp_path)[0]
    assert record['phases_seconds'] == {'fetch': 5, 'process': 10, 'other': 1}
    assert record['duration_seconds'] == 16
    assert record['phase_calls']['process'] == 2
    assert record['status'] == 'success'


def test_failed_phase_is_saved_without_exception_message(monkeypatch, tmp_path):
    clock = [0.0]
    monkeypatch.setattr(timing.time, 'perf_counter', lambda: clock[0])

    @timing.profile_run('export')
    def export(run, bundle_root):
        with timing.phase('fetch'):
            clock[0] += 4
            raise ValueError('secret URL must not be persisted')

    with pytest.raises(ValueError, match='secret URL'):
        export(NS(id='r1'), tmp_path)
    record = records(tmp_path)[0]
    assert record['phases_seconds']['fetch'] == 4
    assert record['error_type'] == 'ValueError'
    assert record['status'] == 'error'
    assert 'secret' not in json.dumps(record)
    assert timing._active.get() is None


def test_diagnostic_write_failure_preserves_success_and_original_error(tmp_path, capsys):
    (tmp_path / 'timings').write_text('not a directory')

    @timing.profile_run('export')
    def export(run, bundle_root, fail=False):
        if fail:
            raise ValueError('original')
        return 42

    assert export(NS(id='r1'), tmp_path) == 42
    with pytest.raises(ValueError, match='original'):
        export(NS(id='r1'), tmp_path, True)
    assert 'could not save' in capsys.readouterr().err


def test_concurrent_records_and_summary_include_reruns(monkeypatch, tmp_path, capsys):
    @timing.profile_run('export')
    def export(run, bundle_root):
        with timing.phase('fetch'):
            pass

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: export(NS(id=str(i)), tmp_path), range(20)))
    assert len(records(tmp_path)) == 20
    monkeypatch.setattr('sys.argv', ['timing', str(tmp_path)])
    timing.main()
    output = capsys.readouterr().out
    assert "'success': 20" in output
    assert 'not parallel job wall time' in output
