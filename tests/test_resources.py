from dataclasses import replace

from algos.td3 import NNConfig
from utils import resources
from utils.envs import make_problem
from utils.resources import GiB, MemoryNeed, Snapshot, check_resources


def test_fit_threshold_reserves_headroom_and_growth():
    snapshot = Snapshot(12*GiB,16*GiB,10*GiB,12*GiB)
    need = MemoryNeed(2*GiB,2*GiB)
    decision = check_resources(need,snapshot,MemoryNeed(4*GiB,GiB))
    assert decision.allowed and decision.additional_batches == 3
    assert decision.ram_budget == 6*GiB
    assert check_resources(need,replace(snapshot,ram_available=GiB)).reason == 'waiting for RAM'
    assert check_resources(need,replace(snapshot,gpu_available=GiB)).reason == 'waiting for GPU memory'


def test_cpu_admission_does_not_require_gpu_memory():
    assert check_resources(MemoryNeed(GiB),Snapshot(8*GiB,16*GiB)).allowed


def test_td3_estimate_includes_full_replay_and_scales_with_seeds():
    cfg = NNConfig()
    problem = make_problem('nlqr_energy',gamma=.5)
    small = resources.estimate_batch('td3-nn',problem,cfg,8,'cuda:0')
    large = resources.estimate_batch('td3-nn',problem,cfg,32,'cuda:0')
    replay = 8*32*cfg.total_steps*(problem.n_state+problem.n_control+1)
    assert large.ram > replay+GiB
    assert large.ram > small.ram and large.gpu > small.gpu
    shorter = resources.estimate_batch('td3-nn',problem,replace(cfg,total_steps=1000),32,'cuda:0')
    assert shorter.ram < large.ram


def test_controller_reserves_only_remaining_growth(monkeypatch,tmp_path):
    monkeypatch.setattr(resources,'read_snapshot',lambda device: Snapshot(8*GiB,16*GiB,8*GiB,12*GiB))
    controller = resources.ResourceController()
    try:
        path = controller.reserve('one',MemoryNeed(4*GiB,3*GiB),'cuda:0')
        initial = controller.check(MemoryNeed(GiB,GiB),'cuda:0')
        assert initial.ram_budget == 2*GiB
        monkeypatch.setattr(resources,'worker_record',lambda path: dict(pid=7,gpu_reserved=2*GiB))
        monkeypatch.setattr(resources,'resident_bytes',lambda pid: 3*GiB)
        observed = controller.check(MemoryNeed(GiB,GiB),'cuda:0')
        assert observed.ram_budget == 5*GiB
        controller.release('one')
        assert controller.check(MemoryNeed(GiB),'cpu').ram_budget == 6*GiB
    finally:
        controller.close()
