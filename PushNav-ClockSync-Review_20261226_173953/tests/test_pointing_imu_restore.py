from evf.engine.pointing import PointingState


def test_restore_if_current_restores_previous_pointing_after_rejected_solve():
    state = PointingState()

    state.update(51.4, 46.2, 10.0, 12, 0.01)
    previous = state.read()

    state.update(210.0, -35.0, 80.0, 10, 0.02)
    candidate = state.read()

    assert state.restore_if_current(
        previous,
        candidate.last_success_timestamp,
    )

    restored = state.read()
    assert restored.ra_j2000 == previous.ra_j2000
    assert restored.dec_j2000 == previous.dec_j2000
    assert restored.roll == previous.roll
    assert restored.last_success_timestamp == previous.last_success_timestamp


def test_restore_if_current_does_not_overwrite_a_newer_solve():
    state = PointingState()

    state.update(51.4, 46.2, 10.0, 12, 0.01)
    previous = state.read()

    state.update(210.0, -35.0, 80.0, 10, 0.02)
    candidate = state.read()

    state.update(120.0, 15.0, 20.0, 14, 0.01)

    assert not state.restore_if_current(
        previous,
        candidate.last_success_timestamp,
    )

    current = state.read()
    assert current.ra_j2000 == 120.0
    assert current.dec_j2000 == 15.0
