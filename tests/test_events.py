import pytest
from fallguard.events import FallGate


def feed(gate, person, start, end, **kwargs):
    return [event for i in range(round(start*10), round(end*10)+1)
            if (event := gate.update(person, i/10, reliable=True, **kwargs))]


def test_strict_15_and_exactly_once():
    gate = FallGate()
    gate.update(1,0,reliable=True,suspect=True)
    assert not feed(gate,1,0,15,lying=True,immobile=True)
    events = feed(gate,1,15.1,40,lying=True,immobile=True)
    assert len(events) == 1
    assert events[0]['confirmed_at'] == 15.1


def test_standup_cancels_and_bending_is_not_suspicion():
    gate = FallGate()
    gate.update(1,0,reliable=True,suspect=True)
    feed(gate,1,0,10,lying=True,immobile=True)
    gate.update(1,10.1,reliable=True,upright=True)
    assert not feed(gate,1,10.2,40,lying=True,immobile=True)
    assert not feed(gate,2,0,40,lying=False,immobile=True)


def test_missing_observation_restarts_clock():
    gate = FallGate()
    gate.update(1,0,reliable=True,suspect=True)
    feed(gate,1,0,10,lying=True,immobile=True)
    gate.update(1,10.1,reliable=False)
    assert not feed(gate,1,20,35,lying=True,immobile=True)
    assert len(feed(gate,1,35.1,36,lying=True,immobile=True)) == 1


def test_missing_frames_without_explicit_loss_and_multiple_people():
    gate = FallGate()
    for person in (1,2): gate.update(person,0,reliable=True,suspect=True)
    feed(gate,1,0,10,lying=True,immobile=True)
    assert not feed(gate,1,11,26,lying=True,immobile=True)
    assert len(feed(gate,1,26.1,27,lying=True,immobile=True)) == 1
    assert len(feed(gate,2,0,16,lying=True,immobile=True)) == 1


def test_lying_without_fall_never_alerts_and_moving_breaks_chain():
    gate = FallGate()
    assert not feed(gate,1,0,20,lying=True,immobile=True)
    gate.update(1,20.1,reliable=True,suspect=True)
    feed(gate,1,20.2,30,lying=True,immobile=True)
    gate.update(1,30.1,reliable=True,lying=True,immobile=False)
    assert not feed(gate,1,30.2,45.2,lying=True,immobile=True)


def test_source_time_independent_of_processing_speed():
    def simulate(extra_work):
        gate = FallGate(); gate.update(1,0,reliable=True,suspect=True)
        events=[]
        for i in range(200):
            for _ in range(extra_work): pass
            event=gate.update(1,i/10,reliable=True,lying=True,immobile=True)
            if event: events.append(event['confirmed_at'])
        return events
    assert simulate(0) == simulate(1000) == [15.1]


def test_invalid_clock_and_threshold():
    with pytest.raises(ValueError): FallGate(seconds=14)
    gate=FallGate(); gate.update(1,10,reliable=True)
    with pytest.raises(ValueError): gate.update(1,9,reliable=True)
