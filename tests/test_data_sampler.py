from itertools import islice

from utils.data_sampler import DistInfiniteBatchSampler, InfiniteBatchSampler


def _batches(sampler, count):
    return list(islice(iter(sampler), count))


def test_fill_last_preserves_order_without_shuffle():
    sampler = InfiniteBatchSampler(
        dataset_len=5, batch_size=4, shuffle=False, fill_last=True
    )

    assert _batches(sampler, 2) == [(0, 1, 2, 3), (4, 0, 1, 2)]


def test_fill_last_repeats_tiny_dataset_to_a_full_batch():
    sampler = InfiniteBatchSampler(
        dataset_len=1, batch_size=4, shuffle=False, fill_last=True
    )

    assert _batches(sampler, 1) == [(0, 0, 0, 0)]


def test_resume_skips_batches_in_the_saved_epoch():
    common = {
        "dataset_len": 8,
        "batch_size": 2,
        "seed_for_all_rank": 17,
        "shuffle": True,
        "fill_last": True,
        "start_ep": 4,
    }
    complete = _batches(InfiniteBatchSampler(**common), 4)
    resumed = _batches(InfiniteBatchSampler(**common, start_it=2), 2)

    assert resumed == complete[2:]


def test_distributed_fill_last_handles_dataset_smaller_than_global_batch():
    samplers = [
        DistInfiniteBatchSampler(
            world_size=3,
            rank=rank,
            dataset_len=1,
            glb_batch_size=6,
            shuffle=False,
            fill_last=True,
        )
        for rank in range(3)
    ]

    assert all(len(sampler) == 1 for sampler in samplers)
    assert all(_batches(sampler, 1) == [[0, 0]] for sampler in samplers)


def test_distributed_fill_last_is_seeded_and_reproducible():
    kwargs = {
        "world_size": 2,
        "dataset_len": 3,
        "glb_batch_size": 4,
        "same_seed_for_all_ranks": 23,
        "shuffle": True,
        "fill_last": True,
    }
    first = [
        _batches(DistInfiniteBatchSampler(rank=rank, **kwargs), 1) for rank in range(2)
    ]
    second = [
        _batches(DistInfiniteBatchSampler(rank=rank, **kwargs), 1) for rank in range(2)
    ]

    assert first == second
