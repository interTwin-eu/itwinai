# --------------------------------------------------------------------------------------
# Part of the interTwin Project: https://www.intertwin.eu/
#
# Created by: Shri Raj Bisaria
#
# Credit:
# - Shri Raj Bisaria <raj972192@gmail.com> - Galgotias University
# --------------------------------------------------------------------------------------

import multiprocessing as mp
import time
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

from torch.profiler import ProfilerActivity

from itwinai.constants import PROFILING_AVG_NAME
from itwinai.torch.profiling.profiler import profile_torch_trainer


class _DummyStrategy:
    name = "torch-ddp"

    def __init__(self, rank: int, world_size: int) -> None:
        self._rank = rank
        self._world_size = world_size

    def global_rank(self) -> int:
        return self._rank

    def global_world_size(self) -> int:
        return self._world_size


class _SyncMLFlowLogger:
    def __init__(self, rank: int, barrier, out_queue) -> None:
        self._rank = rank
        self._barrier = barrier
        self._out_queue = out_queue

    def should_log(self, batch_idx: int | None = None) -> bool:
        return True

    def log(self, item: str, identifier: str, kind: str) -> None:
        self._barrier.wait(timeout=60)
        if self._rank == 0:
            # Delay rank 0 slightly so rank 1 exits the TempDir context first if shared.
            time.sleep(0.1)
        path = Path(item)
        assert path.name == f"{PROFILING_AVG_NAME}.csv"
        assert path.is_file()
        self._out_queue.put((self._rank, str(path.parent), identifier))


class _DummyTrainer:
    enable_torch_profiling = True
    epochs = 1
    profiling_wait_epochs = 0
    profiling_warmup_epochs = 0
    store_torch_profiling_traces = False
    run_name = "test"

    def __init__(self, rank: int, world_size: int, logger) -> None:
        self.strategy = _DummyStrategy(rank=rank, world_size=world_size)
        self.mlflow_logger = logger
        self.profiler = None

    @profile_torch_trainer
    def train(self) -> str:
        self.profiler.step()
        return "done"


def _concurrent_worker(rank: int, barrier, out_queue, err_queue) -> None:
    try:
        logger = _SyncMLFlowLogger(rank=rank, barrier=barrier, out_queue=out_queue)
        trainer = _DummyTrainer(rank=rank, world_size=2, logger=logger)
        trainer.train()
    except Exception as exc:
        err_queue.put((rank, type(exc).__name__, str(exc)))


def test_profile_torch_trainer_cpu_only_omits_cuda_activity():
    """CUDA profiling should not be requested when CUDA is unavailable."""
    captured_activities = []

    class _FakeProfile:
        def __init__(self, activities, **kwargs):
            captured_activities.append(activities)
            self.profiler = MagicMock()

        def __enter__(self):
            return self.profiler

        def __exit__(self, exc_type, exc, tb):
            return False

    trainer = _DummyTrainer(rank=0, world_size=1, logger=None)
    with (
        patch("itwinai.torch.profiling.profiler.torch.cuda.is_available", return_value=False),
        patch("itwinai.torch.profiling.profiler.profile", side_effect=_FakeProfile),
    ):
        assert trainer.train() == "done"

    assert captured_activities == [[ProfilerActivity.CPU]]


def test_profile_torch_trainer_cpu_no_cuda_warning():
    """Running the real CPU profiler on CPU-only hosts emits no CUDA availability warning."""
    trainer = _DummyTrainer(rank=0, world_size=1, logger=None)
    with (
        patch("itwinai.torch.profiling.profiler.torch.cuda.is_available", return_value=False),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        assert trainer.train() == "done"

    cuda_warnings = [
        str(w.message) for w in caught if "CUDA is not available" in str(w.message)
    ]
    assert cuda_warnings == []


def test_profile_torch_trainer_skips_non_logging_worker():
    """Workers filtered by logger.should_log() must skip temp CSV creation and logging."""
    logger = MagicMock()
    logger.should_log.return_value = False
    trainer = _DummyTrainer(rank=1, world_size=2, logger=logger)

    assert trainer.train() == "done"
    logger.should_log.assert_called_once_with()
    logger.log.assert_not_called()


def test_profile_torch_trainer_concurrent_workers_use_isolated_temp_dirs():
    """Concurrent workers must not collide on a shared /tmp CSV path."""
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    out_queue = ctx.Queue()
    err_queue = ctx.Queue()

    procs = [
        ctx.Process(target=_concurrent_worker, args=(rank, barrier, out_queue, err_queue))
        for rank in (0, 1)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    assert err_queue.empty(), f"Worker raised errors: {err_queue.get()}"
    entries = [out_queue.get(timeout=5) for _ in procs]
    temp_dirs = [entry[1] for entry in entries]
    assert len(set(temp_dirs)) == 2
    for temp_dir in temp_dirs:
        assert not Path(temp_dir).exists()
