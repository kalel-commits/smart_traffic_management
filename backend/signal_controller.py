"""
Adaptive traffic signal state machine.

Models a single-ring intersection controller for N lanes/approaches. At most one
lane is ever in GREEN or YELLOW at a time; every other lane is RED. A RED_CLEARANCE
(all-red) interval is enforced between every YELLOW phase and the next lane's GREEN,
so conflicting green signals and abrupt phase jumps are structurally impossible.

Normal operation: the lane with the highest live vehicle density is granted GREEN
for a duration computed from that density, clamped to [min_green, max_green].

Emergency operation: a lane carrying a detected emergency vehicle preempts the
normal density-based selection, but only after the currently active lane has
served its minimum green time (so a phase is never cut instantly) and always via
the same YELLOW -> RED_CLEARANCE -> GREEN sequence. Emergency priority naturally
expires once the emergency flag clears for that lane (or a hard safety cap is
reached), after which normal adaptive control resumes.
"""
import time as time_module
from dataclasses import dataclass
from typing import Dict, Optional, Set

GREEN = "GREEN"
YELLOW = "YELLOW"
RED_CLEARANCE = "RED_CLEARANCE"
RED = "RED"

VALID_PHASES = {GREEN, YELLOW, RED_CLEARANCE, RED}


@dataclass
class LanePhase:
    lane_id: int
    phase: str
    green_duration: float = 0.0
    is_emergency: bool = False
    elapsed_in_phase: float = 0.0


class SignalController:
    """Single-ring adaptive signal controller with emergency preemption."""

    def __init__(self, lane_ids, min_green: float = 10.0, max_green: float = 90.0,
                 base_green: float = 15.0, vehicle_multiplier: float = 1.5,
                 yellow_duration: float = 3.0, red_clearance_duration: float = 2.0,
                 emergency_green_duration: float = 20.0,
                 emergency_max_duration: float = 45.0,
                 now: Optional[float] = None):
        if not lane_ids:
            raise ValueError("SignalController requires at least one lane_id")

        self.lane_ids = list(lane_ids)
        self.min_green = min_green
        self.max_green = max_green
        self.base_green = base_green
        self.vehicle_multiplier = vehicle_multiplier
        self.yellow_duration = yellow_duration
        self.red_clearance_duration = red_clearance_duration
        self.emergency_green_duration = emergency_green_duration
        self.emergency_max_duration = emergency_max_duration

        start = now if now is not None else time_module.time()
        self.active_lane = self.lane_ids[0]
        self.phase = GREEN
        self.phase_started_at = start
        self.current_green_duration = self.min_green
        self.is_emergency_phase = False
        self._pending_next_lane: Optional[int] = None
        self._pending_is_emergency = False
        self.last_transition_reason = "startup"

    def calculate_green_duration(self, vehicle_count: int) -> float:
        """Real formula: base_time + vehicle_count * multiplier, clamped to [min, max]."""
        duration = self.base_green + vehicle_count * self.vehicle_multiplier
        return max(self.min_green, min(self.max_green, duration))

    def add_lane(self, lane_id: int) -> None:
        if lane_id not in self.lane_ids:
            self.lane_ids.append(lane_id)

    def remove_lane(self, lane_id: int) -> None:
        if lane_id in self.lane_ids and len(self.lane_ids) > 1:
            self.lane_ids.remove(lane_id)
            if self.active_lane == lane_id:
                self.active_lane = self.lane_ids[0]

    def _select_next_lane(self, vehicle_counts: Dict[int, int], emergency_lanes: Set[int]):
        candidates = sorted(l for l in emergency_lanes if l in self.lane_ids)
        if candidates:
            return candidates[0], True

        best_lane = self.lane_ids[0]
        best_count = -1
        for lane_id in self.lane_ids:
            count = vehicle_counts.get(lane_id, 0)
            if count > best_count:
                best_count = count
                best_lane = lane_id
        return best_lane, False

    def tick(self, now: Optional[float] = None,
             vehicle_counts: Optional[Dict[int, int]] = None,
             emergency_lanes: Optional[Set[int]] = None) -> Dict[int, LanePhase]:
        """Advance the state machine by one evaluation step and return per-lane phase state."""
        if now is None:
            now = time_module.time()
        vehicle_counts = vehicle_counts or {}
        emergency_lanes = set(emergency_lanes or set())

        elapsed = now - self.phase_started_at

        if self.phase == GREEN:
            if self.is_emergency_phase:
                expired = (
                    (elapsed >= self.min_green and self.active_lane not in emergency_lanes)
                    or elapsed >= self.emergency_max_duration
                )
                reason = "emergency_cleared" if expired and elapsed < self.emergency_max_duration else "emergency_max_duration"
            else:
                emergency_elsewhere = bool(emergency_lanes - {self.active_lane})
                expired = elapsed >= self.current_green_duration or (
                    emergency_elsewhere and elapsed >= self.min_green
                )
                reason = "emergency_preempt" if emergency_elsewhere and elapsed < self.current_green_duration else "green_expired"

            if expired:
                self.phase = YELLOW
                self.phase_started_at = now
                self.last_transition_reason = reason

        elif self.phase == YELLOW:
            if elapsed >= self.yellow_duration:
                self.phase = RED_CLEARANCE
                self.phase_started_at = now
                self._pending_next_lane, self._pending_is_emergency = self._select_next_lane(
                    vehicle_counts, emergency_lanes
                )
                self.last_transition_reason = "yellow_complete"

        elif self.phase == RED_CLEARANCE:
            if elapsed >= self.red_clearance_duration:
                next_lane = self._pending_next_lane if self._pending_next_lane is not None else self.active_lane
                is_emergency = self._pending_is_emergency
                self.active_lane = next_lane
                self.phase = GREEN
                self.phase_started_at = now
                self.is_emergency_phase = is_emergency
                if is_emergency:
                    self.current_green_duration = self.emergency_green_duration
                else:
                    self.current_green_duration = self.calculate_green_duration(
                        vehicle_counts.get(next_lane, 0)
                    )
                self.last_transition_reason = "emergency_activated" if is_emergency else "adaptive_selection"

        return self._states(now, vehicle_counts)

    def _states(self, now: float, vehicle_counts: Dict[int, int]) -> Dict[int, LanePhase]:
        elapsed = now - self.phase_started_at
        states: Dict[int, LanePhase] = {}
        for lane_id in self.lane_ids:
            active = lane_id == self.active_lane
            phase = self.phase if active else RED
            states[lane_id] = LanePhase(
                lane_id=lane_id,
                phase=phase,
                green_duration=self.current_green_duration if active else 0.0,
                is_emergency=bool(active and self.is_emergency_phase),
                elapsed_in_phase=elapsed if active else 0.0,
            )
        return states

    def to_dict(self, now: Optional[float] = None) -> dict:
        if now is None:
            now = time_module.time()
        return {
            "active_lane": self.active_lane,
            "phase": self.phase,
            "is_emergency_phase": self.is_emergency_phase,
            "current_green_duration": self.current_green_duration,
            "elapsed_in_phase": now - self.phase_started_at,
            "last_transition_reason": self.last_transition_reason,
        }
