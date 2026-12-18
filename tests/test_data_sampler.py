from itertools import islice

from utils.data_sampler import DistInfiniteBatchSampler, InfiniteBatchSampler


def test_resume_skips_batches_only_in_first_epoch():
    sampler = InfiniteBatchSampler(6, 2, shuffle=False, start_ep=2, start_it=1)
    assert list(islice(sampler, 3)) == [(2, 3), (4, 5), (0, 1)]


def test_distributed_resume_matches_uninterrupted_batches():
    for rank in range(2):
        full = DistInfiniteBatchSampler(2, rank, 12, 4, start_ep=2)
        resumed = DistInfiniteBatchSampler(2, rank, 12, 4, start_ep=2, start_it=1)
        assert list(islice(resumed, 3)) == list(islice(full, 1, 4))
