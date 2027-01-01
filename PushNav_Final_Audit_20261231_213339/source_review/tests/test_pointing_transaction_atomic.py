import threading

from evf.engine.pointing import PointingState


def test_rejected_solve_is_not_visible_during_pointing_transaction():
    state = PointingState()
    state.update(51.4, 46.2, 10.0, 12, 0.01)
    previous = state.read()

    reader_started = threading.Event()
    reader_finished = threading.Event()
    observed = []

    def read_state():
        reader_started.set()
        observed.append(state.read())
        reader_finished.set()

    with state.transaction():
        state.update(210.0, -35.0, 80.0, 10, 0.02)
        candidate = state.read()

        assert state.restore_if_current(
            previous,
            candidate.last_success_timestamp,
        )

        reader = threading.Thread(target=read_state)
        reader.start()

        assert reader_started.wait(timeout=1.0)
        assert not reader_finished.wait(timeout=0.05)

    reader.join(timeout=2.0)

    assert not reader.is_alive()
    assert reader_finished.is_set()
    assert len(observed) == 1
    assert observed[0].ra_j2000 == previous.ra_j2000
    assert observed[0].dec_j2000 == previous.dec_j2000


def test_committed_solve_becomes_visible_after_transaction():
    state = PointingState()

    with state.transaction():
        state.update(120.0, 15.0, 20.0, 14, 0.01)

    current = state.read()
    assert current.ra_j2000 == 120.0
    assert current.dec_j2000 == 15.0
