import json
import shutil

import numpy as np
import pytest

from utils import continuation, benchmarks, scheduling, rollouts
from utils.continuation import inspect


def test_resume_reuses_saved_batches_and_preserves_seed_order(tmp_path,monkeypatch):
    config = dict(total_steps=8,horizon=2,n_checkpoints=2,eval_horizon=32)
    source = rollouts.run('monte_carlo',n_seeds=3,workers=1,seed_batch_size=2,
                          gamma=.5,overrides=config,out_dir=tmp_path/'source')
    expected,_ = rollouts.load(source)
    dest = tmp_path/'continuation'
    shutil.copytree(source,dest)
    (dest/'arrays.npz').unlink()
    (dest/'meta.json').unlink()
    shutil.rmtree(dest/'batches/00001')
    # The original experiment predates backend metadata.
    path = dest/'batches/00000/meta.json'
    old = json.loads(path.read_text())
    old.pop('torch_adam_backend',None)
    path.write_text(json.dumps(old))
    saved_bytes = (dest/'batches/00000/arrays.npz').read_bytes()
    calls = []
    original = rollouts._run_chunk
    def train(*args):
        calls.extend(args[4].tolist())
        return original(*args)
    monkeypatch.setattr(rollouts,'_run_chunk',train)
    rollouts.run('monte_carlo',n_seeds=3,workers=1,seed_batch_size=2,gamma=.5,
                 overrides=config,out_dir=dest,resume=True)
    actual,meta = rollouts.load(dest)
    assert calls == expected['seeds'][2:].tolist()
    np.testing.assert_array_equal(actual['seeds'],expected['seeds'])
    np.testing.assert_array_equal(actual['gaps'],expected['gaps'])
    assert (dest/'batches/00000/arrays.npz').read_bytes() == saved_bytes
    assert actual['seed_adam_backend'].tolist() == ['legacy_unrecorded']*2+['not_used']
    assert len(meta['continuation_batches']) == 2
    assert 'wall_seconds' not in meta
    assert 'experiment_elapsed_seconds' not in actual
    calls.clear()
    rollouts.run('monte_carlo',n_seeds=3,workers=1,seed_batch_size=2,gamma=.5,
                 overrides=config,out_dir=dest,resume=True)
    assert not calls
    with pytest.raises(ValueError,match='configuration'):
        rollouts.run('monte_carlo',n_seeds=3,workers=1,seed_batch_size=2,gamma=.5,
                     overrides=dict(config,total_steps=10),out_dir=dest,resume=True)


@pytest.mark.parametrize('new_size', [1, 4])
def test_resume_regroups_remaining_seeds(tmp_path, monkeypatch, new_size):
    config = dict(total_steps=4,horizon=2,n_checkpoints=1,eval_horizon=32)
    dest = rollouts.run('monte_carlo',n_seeds=7,workers=1,seed_batch_size=2,gamma=.5,
                        overrides=config,out_dir=tmp_path/'run')
    expected, _ = rollouts.load(dest)
    (dest/'meta.json').unlink()
    # Noncontiguous completed batches must retain canonical seed order.
    shutil.rmtree(dest/'batches/00000')
    shutil.rmtree(dest/'batches/00002')
    saved = {p: p.read_bytes() for p in (dest/'batches').rglob('*') if p.is_file()}
    calls = []
    original = rollouts._run_chunk
    def train(*args):
        calls.append(args[4].tolist())
        return original(*args)
    monkeypatch.setattr(rollouts, '_run_chunk', train)
    rollouts.run('monte_carlo',n_seeds=7,workers=1,seed_batch_size=new_size,gamma=.5,
                 overrides=config,out_dir=dest,resume=True)
    actual, _ = rollouts.load(dest)
    assert [seed for batch in calls for seed in batch] == expected['seeds'][[0,1,4,5]].tolist()
    assert max(map(len,calls)) == new_size
    np.testing.assert_array_equal(actual['gaps'], expected['gaps'])
    np.testing.assert_array_equal(actual['seeds'], expected['seeds'])
    assert all(p.read_bytes() == data for p,data in saved.items())
    # A second interruption/resume can discover mixed saved batch sizes.
    (dest/'meta.json').unlink()
    calls.clear()
    rollouts.run('monte_carlo',n_seeds=7,workers=1,seed_batch_size=3,gamma=.5,
                 overrides=config,out_dir=dest,resume=True)
    assert not calls
    np.testing.assert_array_equal(rollouts.load(dest)[0]['gaps'], expected['gaps'])


def test_continuation_snapshot_and_rerun_leave_source_untouched(tmp_path,monkeypatch):
    source,destination = tmp_path/'original',tmp_path/'new'
    (source/'lqr').mkdir(parents=True)
    info = dict(seeds=256,steps_per_seed=1_000_000,master_seed=0,checkpoints=100,
                profile='matched-bounded-lqr',algorithms=[],cases=[])
    original = json.dumps(info)
    (source/'lqr/problems.json').write_text(original)
    (source/'lqr/raw-data').write_bytes(b'preserve me')
    calls = []
    monkeypatch.setattr(scheduling,'run_comparison_jobs',lambda jobs,workers,cpu_workers:calls.append('queue'))
    def new_suite(root,**kwargs):
        assert kwargs['seeds'] == 256 and kwargs['count'] == 10
        assert kwargs['prepare_only']
        root.mkdir()
        (root/'problems.json').write_text(json.dumps(info))
    monkeypatch.setattr(benchmarks,'run_suite',new_suite)
    monkeypatch.setattr(benchmarks,'comparison_report',lambda roots,out:calls.append('report'))
    continuation.continue_comparison(source,destination)
    assert calls == ['report']  # the manifest lists no algorithms: nothing to queue
    assert (destination/'lqr/raw-data').read_bytes() == b'preserve me'
    calls.clear()
    continuation.continue_comparison(source,destination)
    assert calls == ['report']  # the manifest lists no algorithms: nothing to queue
    assert (source/'lqr/problems.json').read_text() == original
    assert (source/'lqr/raw-data').read_bytes() == b'preserve me'
    with pytest.raises(ValueError,match='separate'):
        continuation.continue_comparison(source,source)


def test_resume_rejects_duplicate_cached_seeds(tmp_path):
    config = dict(total_steps=4,horizon=2,n_checkpoints=1,eval_horizon=32)
    dest = rollouts.run('monte_carlo',n_seeds=3,workers=1,seed_batch_size=2,gamma=.5,
                        overrides=config,out_dir=tmp_path/'run')
    (dest/'meta.json').unlink()
    shutil.copytree(dest/'batches/00000',dest/'batches/00002')
    with pytest.raises(ValueError,match='duplicate cached seed IDs'):
        rollouts.run('monte_carlo',n_seeds=3,workers=1,seed_batch_size=3,gamma=.5,
                     overrides=config,out_dir=dest,resume=True)


def test_inspection_includes_nonlinear_saved_and_untouched_cases(tmp_path):
    root = tmp_path/'nlqr'
    root.mkdir()
    manifest = dict(seeds=3,steps_per_seed=4,algorithms=['monte_carlo'],cases=[
        dict(id='nlqr_00'),dict(id='nlqr_01')])
    (root/'problems.json').write_text(json.dumps(manifest))
    folder = rollouts.run('monte_carlo','nlqr_energy',n_seeds=3,workers=1,seed_batch_size=2,
        gamma=.5,overrides=dict(total_steps=4,horizon=2,n_checkpoints=1,eval_horizon=32),
        out_dir=root/'nlqr_00'/'monte_carlo')
    (folder/'meta.json').unlink()
    shutil.rmtree(folder/'batches/00001')
    rows = inspect(tmp_path)
    assert [(r['problem_id'],r['saved_seeds'],r['remaining_seeds']) for r in rows] == [
        ('nlqr_00',2,1),('nlqr_01',0,3)]
