"""Robot-local motion guard logic. The ROS command output is a separate integration."""
import math


MAX_LINEAR = 0.05
MAX_ANGULAR = 0.30
# The PPO controller's native control tick is 250 ms. Allow measured inference
# and relay jitter, while staying below Meridian's 350 ms deadman. Sensor
# freshness remains independently limited by SENSOR_TIMEOUT.
COMMAND_TIMEOUT = 0.33
SENSOR_TIMEOUT = 0.30
# Minimum LiDAR raw-ray stop distance. Keep the protective stop active while
# allowing the close passes needed by the supervised obstacle-navigation demo.
CLEARANCE = 0.20
# Persistent tolerance for the LDS-02's observed raw-ray dropouts.
# Geometry, clearance, speed limits, and watchdog checks remain independent.
MIN_VALID_FRACTION = 0.87
MAX_INVALID_CLUSTER = 7
# Retain the old relay flag as a compatibility alias; it now selects the same
# thresholds as the default mode.
SUPERVISED_MIN_VALID_FRACTION = MIN_VALID_FRACTION
SUPERVISED_MAX_INVALID_CLUSTER = MAX_INVALID_CLUSTER
# The LDS-02 occasionally contracts its reported ray count during motion. Use
# angle_min/angle_max/increment to measure actual sweep span; allow up to five
# seam beams so 4.x-beam measured gaps do not round into a false geometry stop.
MAX_MISSING_SCAN_BEAMS = 5
ZERO = (0.0, 0.0)


def clearance_issue(ranges, range_min, range_max, increment, angle_min,
                    min_valid_fraction=MIN_VALID_FRACTION,
                    max_invalid_cluster=MAX_INVALID_CLUSTER, angle_max=None):
    """Require a complete sweep and protective raw-ray clearance."""
    span = (len(ranges) * increment if angle_max is None
            else angle_max - angle_min + increment)
    if (len(ranges) < 24 or not all(map(
            math.isfinite, (range_min, range_max, increment, angle_min, span)))
            or not 0 <= range_min <= CLEARANCE < range_max
            or increment <= 0
            or span <= 0
            or span < math.tau - max(MAX_MISSING_SCAN_BEAMS * increment, 0.05)
            or span > math.tau + max(2 * increment, 0.05)):
        return "invalid_scan_geometry"
    nearest = math.inf
    valid = 0
    invalid = []
    for distance in ranges:
        is_valid = math.isfinite(distance) and range_min <= distance <= range_max
        invalid.append(not is_valid)
        if is_valid:
            valid += 1
            nearest = min(nearest, distance)
    if (not 0 < min_valid_fraction <= 1 or max_invalid_cluster < 0
            or nearest == math.inf or valid < math.ceil(len(ranges) * min_valid_fraction)):
        return "insufficient_valid_raw_rays"
    longest_internal = current_gap = 0
    for missing in invalid:
        current_gap = current_gap + 1 if missing else 0
        longest_internal = max(longest_internal, current_gap)
    leading_gap = 0
    while leading_gap < len(invalid) and invalid[leading_gap]:
        leading_gap += 1
    trailing_gap = 0
    while trailing_gap < len(invalid) and invalid[len(invalid) - 1 - trailing_gap]:
        trailing_gap += 1
    coverage_shortfall = max(0.0, math.tau - span)
    missing_beams = math.ceil(max(0.0, coverage_shortfall / increment - 1e-9))
    seam_gap = leading_gap + trailing_gap + missing_beams
    if max(longest_internal, seam_gap) > max_invalid_cluster:
        return "clustered_invalid_raw_rays"
    return "protective_clearance" if nearest <= CLEARANCE else None


class MotionGuard:
    """Evaluate on a robot-local monotonic timer, independently of incoming commands."""
    def __init__(self):
        self.estopped = False
        self.armed = False
        self.deadline = 0.0
        self.command = None
        self.command_at = 0.0
        self.reason = "disarmed"

    def stop(self, reason):
        self.armed = False
        self.command = None
        self.reason = reason
        return ZERO

    def emergency_stop(self):
        self.estopped = True
        return self.stop("emergency_stop")

    def arm(self, now, duration, health_issue):
        """Called by the robot-local operator path after checking current health."""
        if self.estopped:
            return False
        if self.armed or health_issue or not math.isfinite(duration) or not 0 < duration <= 10:
            return False
        self.command = None
        self.command_at = now
        self.deadline = now + duration
        self.armed = True
        self.reason = "awaiting_command"
        return True

    def propose(self, now, linear, angular):
        if not self.armed:
            return False
        if now - self.command_at >= COMMAND_TIMEOUT or now >= self.deadline:
            self.stop("command_watchdog" if now < self.deadline else "arm_window_elapsed")
            return False
        if not all(map(math.isfinite, (linear, angular))):
            self.stop("invalid_command")
            return False
        self.command_at = now
        self.command = (min(MAX_LINEAR, max(0.0, linear)),
                        min(MAX_ANGULAR, max(-MAX_ANGULAR, angular)))
        return True

    def tick(self, now, scan_at, odom_at, scan_issue, exclusive_output):
        if not self.armed:
            return ZERO
        if not exclusive_output:
            return self.stop("command_arbitration")
        if scan_at is None or not 0 <= now - scan_at < SENSOR_TIMEOUT:
            return self.stop("stale_scan")
        if odom_at is None or not 0 <= now - odom_at < SENSOR_TIMEOUT:
            return self.stop("stale_odom")
        if scan_issue:
            return self.stop(scan_issue)
        if now >= self.deadline:
            return self.stop("arm_window_elapsed")
        if now - self.command_at >= COMMAND_TIMEOUT:
            return self.stop("command_watchdog")
        if self.command is None:
            return ZERO
        self.reason = "command"
        return self.command
