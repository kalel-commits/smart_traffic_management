"""
Tests for the adaptive signal state machine (backend/signal_controller.py):
density-based green selection, min/max green enforcement, yellow transition,
red-clearance interval, no-conflicting-greens, and emergency preemption/expiry.
"""
import pytest

from signal_controller import SignalController, GREEN, YELLOW, RED_CLEARANCE, RED


def make_controller(**overrides):
    defaults = dict(
        lane_ids=[1, 2, 3, 4],
        min_green=10.0,
        max_green=90.0,
        base_green=15.0,
        vehicle_multiplier=1.5,
        yellow_duration=3.0,
        red_clearance_duration=2.0,
        emergency_green_duration=20.0,
        emergency_max_duration=45.0,
        now=0.0,
    )
    defaults.update(overrides)
    return SignalController(**defaults)


def only_one_active(states):
    active = [lid for lid, s in states.items() if s.phase != RED]
    return len(active) <= 1


class TestGreenDurationFormula:
    def test_base_and_multiplier(self):
        c = make_controller()
        assert c.calculate_green_duration(0) == 15.0
        assert c.calculate_green_duration(10) == 30.0  # 15 + 10*1.5

    def test_clamped_to_min(self):
        c = make_controller(base_green=5.0, min_green=10.0)
        assert c.calculate_green_duration(0) == 10.0

    def test_clamped_to_max(self):
        c = make_controller(max_green=40.0)
        assert c.calculate_green_duration(1000) == 40.0


class TestNoConflictingGreens:
    def test_only_one_lane_non_red_at_startup(self):
        c = make_controller()
        states = c.tick(now=0.0, vehicle_counts={1: 5, 2: 5, 3: 5, 4: 5})
        assert only_one_active(states)

    def test_only_one_lane_non_red_through_a_full_cycle(self):
        c = make_controller()
        t = 0.0
        counts = {1: 3, 2: 8, 3: 1, 4: 0}
        for _ in range(200):
            states = c.tick(now=t, vehicle_counts=counts)
            assert only_one_active(states), f"multiple active lanes at t={t}: {states}"
            t += 0.5


class TestPhaseSequence:
    def test_green_then_yellow_then_red_clearance_then_green(self):
        c = make_controller(min_green=2.0, yellow_duration=1.0, red_clearance_duration=1.0)
        counts = {1: 1, 2: 1, 3: 1, 4: 1}

        s = c.tick(now=0.0, vehicle_counts=counts)
        assert s[1].phase == GREEN
        green_duration = s[1].green_duration

        s = c.tick(now=green_duration - 0.01, vehicle_counts=counts)
        assert s[1].phase == GREEN  # not expired yet

        s = c.tick(now=green_duration + 0.01, vehicle_counts=counts)
        assert s[1].phase == YELLOW

        s = c.tick(now=green_duration + 0.01 + 0.5, vehicle_counts=counts)
        assert s[1].phase == YELLOW  # yellow not finished yet

        s = c.tick(now=green_duration + 0.01 + 1.01, vehicle_counts=counts)
        assert s[1].phase == RED_CLEARANCE

        s = c.tick(now=green_duration + 0.01 + 1.01 + 1.01, vehicle_counts=counts)
        # Back to GREEN for whichever lane the adaptive selection picked
        active = [lid for lid, st in s.items() if st.phase == GREEN]
        assert len(active) == 1

    def test_yellow_and_red_clearance_durations_are_enforced_minimums(self):
        c = make_controller(min_green=1.0, yellow_duration=3.0, red_clearance_duration=2.0)
        s = c.tick(now=0.0, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1})
        green_end = s[1].green_duration
        s = c.tick(now=green_end + 0.01, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1})
        assert s[1].phase == YELLOW

        # Still yellow just before yellow_duration elapses
        s = c.tick(now=green_end + 0.01 + 2.99, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1})
        assert s[1].phase == YELLOW


class TestAdaptiveSelection:
    def test_highest_density_lane_selected_next(self):
        c = make_controller(min_green=1.0, yellow_duration=0.5, red_clearance_duration=0.5)
        # Lane 1 starts green; lane 3 has the most traffic and should be selected next.
        counts = {1: 1, 2: 2, 3: 20, 4: 3}
        s = c.tick(now=0.0, vehicle_counts=counts)
        green_end = s[1].green_duration
        t = green_end + 0.01
        s = c.tick(now=t, vehicle_counts=counts)  # -> YELLOW
        t += 0.51
        s = c.tick(now=t, vehicle_counts=counts)  # -> RED_CLEARANCE (selection made here)
        t += 0.51
        s = c.tick(now=t, vehicle_counts=counts)  # -> GREEN for lane 3
        assert s[3].phase == GREEN
        assert s[3].green_duration == c.calculate_green_duration(20)

    def test_tie_breaks_to_lowest_lane_id(self):
        c = make_controller(min_green=1.0, yellow_duration=0.5, red_clearance_duration=0.5)
        counts = {1: 5, 2: 5, 3: 5, 4: 5}
        s = c.tick(now=0.0, vehicle_counts=counts)
        green_end = s[1].green_duration
        t = green_end + 0.01
        c.tick(now=t, vehicle_counts=counts)
        t += 0.51
        c.tick(now=t, vehicle_counts=counts)
        t += 0.51
        s = c.tick(now=t, vehicle_counts=counts)
        assert s[1].phase == GREEN  # lane 1 re-selected on a tie (lowest id)


class TestEmergencyPreemption:
    def test_emergency_elsewhere_preempts_after_min_green(self):
        c = make_controller(min_green=5.0, max_green=90.0, yellow_duration=1.0, red_clearance_duration=1.0)
        counts = {1: 1, 2: 1, 3: 1, 4: 1}

        s = c.tick(now=0.0, vehicle_counts=counts)
        assert s[1].phase == GREEN

        # Before min_green: emergency on lane 3 must NOT cut the green immediately
        s = c.tick(now=2.0, vehicle_counts=counts, emergency_lanes={3})
        assert s[1].phase == GREEN

        # After min_green: emergency elsewhere forces a transition to YELLOW
        s = c.tick(now=5.01, vehicle_counts=counts, emergency_lanes={3})
        assert s[1].phase == YELLOW

    def test_emergency_lane_gets_green_after_safe_transition(self):
        c = make_controller(min_green=1.0, yellow_duration=1.0, red_clearance_duration=1.0,
                             emergency_green_duration=20.0)
        counts = {1: 1, 2: 1, 3: 1, 4: 1}
        t = 0.0
        c.tick(now=t, vehicle_counts=counts)
        t = 1.01
        s = c.tick(now=t, vehicle_counts=counts, emergency_lanes={3})
        assert s[1].phase == YELLOW
        t += 1.01
        s = c.tick(now=t, vehicle_counts=counts, emergency_lanes={3})
        assert s[1].phase == RED_CLEARANCE
        t += 1.01
        s = c.tick(now=t, vehicle_counts=counts, emergency_lanes={3})
        assert s[3].phase == GREEN
        assert s[3].is_emergency is True
        assert only_one_active(s)

    def test_emergency_priority_expires_when_flag_clears(self):
        c = make_controller(min_green=1.0, yellow_duration=0.5, red_clearance_duration=0.5,
                             emergency_green_duration=20.0)
        t = 0.0
        c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1})
        t = 1.01
        c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={3})
        t += 0.51
        c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={3})
        t += 0.51
        s = c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={3})
        assert s[3].phase == GREEN and s[3].is_emergency is True

        # Emergency flag clears immediately, but min_green must still be honored
        t += 0.5
        s = c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes=set())
        assert s[3].phase == GREEN  # min_green not yet satisfied for this phase

        t += 1.0  # now past min_green (1.0s) since emergency green phase started
        s = c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes=set())
        assert s[3].phase == YELLOW  # emergency expired -> normal transition resumes

    def test_emergency_hard_cap_ends_phase_even_if_flag_persists(self):
        c = make_controller(min_green=1.0, yellow_duration=0.5, red_clearance_duration=0.5,
                             emergency_green_duration=20.0, emergency_max_duration=5.0)
        t = 0.0
        c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1})
        t = 1.01
        c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={3})
        t += 0.51
        c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={3})
        t += 0.51
        s = c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={3})
        assert s[3].phase == GREEN and s[3].is_emergency is True
        green_started_at = t

        # Emergency flag never clears, but the hard safety cap (5s) must still fire
        t = green_started_at + 5.01
        s = c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={3})
        assert s[3].phase == YELLOW

    def test_multiple_simultaneous_emergencies_do_not_create_conflicting_greens(self):
        c = make_controller(min_green=1.0, yellow_duration=0.5, red_clearance_duration=0.5)
        t = 0.0
        s = c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={2, 4})
        for _ in range(20):
            t += 0.5
            s = c.tick(now=t, vehicle_counts={1: 1, 2: 1, 3: 1, 4: 1}, emergency_lanes={2, 4})
            assert only_one_active(s)
