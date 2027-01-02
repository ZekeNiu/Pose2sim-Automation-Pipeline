import pytest

from pose2sim_pipeline_gui.capture_control import start_schedule


def clock(rate=None):
    return dict(offset=12_000_000, anchor_ns=6_000_000_000, drift_ppm=rate, uncertainty=1_000_000)


def test_same_future_host_instant_for_fast_slow_and_unmeasured_clock():
    target, ticks = start_schedule(6_000_000_000, dict(fast=clock(100.), slow=clock(-50.), fixed=clock()))
    assert target == 6_650_000_000
    assert ticks == dict(fast=6_662_065_000, slow=6_661_967_500, fixed=6_662_000_000)


@pytest.mark.parametrize("bad", [{}, clock(float("nan")), clock(1001.), dict(clock(), offset=-10**10),
                                 dict(clock(), uncertainty=100_000_000), dict(clock(), anchor_ns=1)])
def test_no_mixed_start_modes_on_uncertain_clock(bad):
    assert start_schedule(6_000_000_000, {"A": clock(), "B": bad}) == (0, {"A": 0, "B": 0})
