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


def _export_record(status, reason, category):
    return {
        'native_history_eligibility': {
            'status': status,
            'reason': reason,
            'category': category,
            'source_lineage': 'no_branch_point',
        }
    }


def test_export_record_reports_planned_history_import_path(tmp_path):
    @timing.profile_run('export')
    def export(run, bundle_root, options):
        return _export_record('native_candidate', 'keys_info_matches_footers', 'direct_copy')

    export(NS(id='r1'), tmp_path, NS(history_import='native'))
    record = records(tmp_path)[0]
    assert record['schema_version'] == 2
    assert record['history_import'] == {
        'requested': 'native',
        'path': 'direct_copy',
        'reason': 'keys_info_matches_footers',
        'category': 'direct_copy',
    }


def test_export_record_reports_sdk_replay_reason(tmp_path):
    @timing.profile_run('export')
    def export(run, bundle_root, options):
        return _export_record('sdk_required', 'unsupported_metadata', 'not_yet_supported')

    export(NS(id='r1'), tmp_path, NS(history_import='native'))
    assert records(tmp_path)[0]['history_import'] == {
        'requested': 'native',
        'path': 'sdk_replay',
        'reason': 'unsupported_metadata',
        'category': 'not_yet_supported',
    }


def test_failed_export_records_null_history_import(tmp_path):
    @timing.profile_run('export')
    def export(run, bundle_root, options):
        raise ValueError('boom')

    with pytest.raises(ValueError):
        export(NS(id='r1'), tmp_path, NS(history_import='native'))
    assert records(tmp_path)[0]['history_import'] is None


def _write_ledger(bundle_root, monkeypatch, project, entries):
    from wandb_migrate.native_history_adapter import LEDGER_FILE, _identity

    monkeypatch.setenv('WANDB_BASE_URL', 'http://target.test')
    target_dir = bundle_root / 'target'
    target_dir.mkdir(exist_ok=True)
    (target_dir / LEDGER_FILE).write_text(json.dumps({
        'imports': {_identity(project, name): entry for name, entry in entries.items()}
    }))


def _import_recorder():
    @timing.profile_run('import')
    def import_run(bundle_root, record, target, sweep_map=None, incremental_tables='replay',
                   target_run_id=None, target_overridden=False, history_import='sdk'):
        return target_run_id or record['id']

    return import_run


def test_import_record_reports_direct_copy_from_ledger(tmp_path, monkeypatch):
    project = 'team/dst'
    _write_ledger(tmp_path, monkeypatch, project, {
        'r1': {'mode': 'NATIVE', 'state': 'SUCCEEDED', 'reason': 'keys_info_matches_footers', 'job_id': 7},
    })
    _import_recorder()(tmp_path, {'id': 'r1'}, NS(path=project), history_import='native')
    assert records(tmp_path)[0]['history_import'] == {
        'requested': 'native',
        'path': 'direct_copy',
        'reason': 'keys_info_matches_footers',
        'category': 'direct_copy',
    }


def test_import_record_reports_sdk_fallback_reason_from_ledger(tmp_path, monkeypatch):
    project = 'team/dst'
    _write_ledger(tmp_path, monkeypatch, project, {
        'r1': {'mode': 'SDK', 'reason': 'target_unavailable'},
    })
    _import_recorder()(tmp_path, {'id': 'r1'}, NS(path=project), history_import='native')
    assert records(tmp_path)[0]['history_import'] == {
        'requested': 'native',
        'path': 'sdk_replay',
        'reason': 'target_unavailable',
        'category': 'native_unavailable',
    }


def test_import_record_without_ledger_uses_record_reason(tmp_path, monkeypatch):
    monkeypatch.setenv('WANDB_BASE_URL', 'http://target.test')
    record = {
        'id': 'r1',
        'native_history_eligibility': {'reason': 'unsupported_metadata', 'status': 'sdk_required'},
    }
    _import_recorder()(tmp_path, record, NS(path='team/dst'), history_import='native')
    assert records(tmp_path)[0]['history_import'] == {
        'requested': 'native',
        'path': 'sdk_replay',
        'reason': 'unsupported_metadata',
        'category': 'not_yet_supported',
    }


def test_import_record_sdk_request_without_ledger_is_sdk_selected(tmp_path, monkeypatch):
    monkeypatch.setenv('WANDB_BASE_URL', 'http://target.test')
    _import_recorder()(tmp_path, {'id': 'r1'}, NS(path='team/dst'), history_import='sdk')
    assert records(tmp_path)[0]['history_import'] == {
        'requested': 'sdk',
        'path': 'sdk_replay',
        'reason': 'sdk_selected',
        'category': 'native_unavailable',
    }


def test_history_import_lookup_failure_yields_null_not_failure(tmp_path, monkeypatch):
    import wandb_migrate.native_history_adapter as adapter

    def broken(bundle, project, run_name):
        raise RuntimeError('ledger unreadable')

    monkeypatch.setattr(adapter, 'native_submission_info', broken)
    import_run = _import_recorder()
    assert import_run(tmp_path, {'id': 'r1'}, NS(path='team/dst'), history_import='native') == 'r1'
    record = records(tmp_path)[0]
    assert record['status'] == 'success'
    assert record['history_import'] is None


def test_timing_record_leaks_no_run_data_or_urls(tmp_path):
    secret = 's3cr3t-t0ken'
    url = 'https://internal.example/path?token=abc'

    @timing.profile_run('export')
    def export(run, bundle_root, options):
        return {
            'config': {'dsn': url},
            'summary': {'token': secret},
            'native_history_eligibility': {
                'status': 'sdk_required',
                'reason': 'unsupported_metadata',
                'category': 'not_yet_supported',
            },
        }

    export(NS(id='r1'), tmp_path, NS(history_import='native'))
    line = (tmp_path / 'timings/runs.jsonl').read_text().splitlines()[0]
    assert secret not in line and 'internal.example' not in line and 'token=abc' not in line


def test_summary_breaks_down_history_import_paths(tmp_path, capsys):
    lines = [
        # v1 record: no history_import field, counted as unknown.
        {'stage': 'export', 'target_project': None, 'status': 'success',
         'duration_seconds': 1.0, 'phases_seconds': {'fetch': 1.0}},
        {'schema_version': 2, 'stage': 'import', 'target_project': 'team/dst',
         'status': 'success', 'duration_seconds': 2.0, 'phases_seconds': {},
         'history_import': {'requested': 'native', 'path': 'direct_copy',
                            'reason': 'keys_info_matches_footers', 'category': 'direct_copy'}},
        {'schema_version': 2, 'stage': 'import', 'target_project': 'team/dst',
         'status': 'success', 'duration_seconds': 4.0, 'phases_seconds': {},
         'history_import': {'requested': 'native', 'path': 'sdk_replay',
                            'reason': 'target_unavailable', 'category': 'native_unavailable'}},
        {'schema_version': 2, 'stage': 'import', 'target_project': 'team/dst',
         'status': 'success', 'duration_seconds': 3.0, 'phases_seconds': {},
         'history_import': {'requested': 'native', 'path': 'sdk_replay',
                            'reason': 'unsupported_metadata', 'category': 'not_yet_supported'}},
        {'schema_version': 2, 'stage': 'import', 'target_project': 'team/dst',
         'status': 'success', 'duration_seconds': 5.0, 'phases_seconds': {},
         'history_import': {'requested': 'sdk', 'path': 'sdk_replay',
                            'reason': 'sdk_selected', 'category': 'native_unavailable'}},
    ]
    (tmp_path / 'timings').mkdir()
    with (tmp_path / 'timings/runs.jsonl').open('w') as handle:
        for row in lines:
            handle.write(json.dumps(row) + '\n')
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr('sys.argv', ['timing', str(tmp_path)])
    timing.main()
    monkeypatch.undo()
    output = capsys.readouterr().out
    assert 'history import paths' in output
    assert 'direct_copy' in output and '1 run(s)' in output
    fallback = output.split('fell back to sdk_replay', 1)[1]
    assert '2 run(s)' in fallback.splitlines()[0]
    assert 'target_unavailable' in fallback and 'unsupported_metadata' in fallback
    assert 'sdk_selected' not in fallback
    assert 'sdk_replay by choice' in output
    assert output.split('sdk_replay by choice', 1)[1].splitlines()[0].strip().startswith('1 run(s)')
    assert 'unknown' in output and output.split('unknown', 1)[1].splitlines()[0].strip().startswith('1 run(s)')
