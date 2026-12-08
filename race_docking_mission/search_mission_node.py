"""Search + docking mission node for the RACE AUV.

States (normal order):
  SEARCH_DESCEND        sink to the next search depth (search_first_descend_limit,
                        then + search_descend_step per leg, up to search_max_depth).
  SEARCH_TURN           turn 360 deg in place. Slower while the factor graph is
                        CANDIDATE and while a tag is in view. Nothing found at
                        the deepest leg -> KILL.
  HOLD                  station found (hold_trigger: factor graph TRACKING, or
                        tag_debounce_count detections). Hold for
                        hold_approach_delay s, then the approach
                        (auto_start_approach; start_approach_topic also works).
  PRE_APPROACH_DESCEND  optional (pre_approach_enabled): straight down to
                        pre_approach_target_depth, settle, then DOCK_APPROACH.
  DOCK_APPROACH         z first to dock_approach_hover_offset_z above the dock
                        point, then x/y to that hover point.
  DOCKING               automatic after auto_docking_hold_time at the hover
                        (start_docking_topic also works): line up just above
                        the dock point, then go down and press.
  DOCKED                inside the docked tolerances (x/y/z/roll/pitch/yaw)
                        for docked_hold_time:
                        publishes docking_accomplished and keeps holding.

Other states:
  SEARCH_WHILE_APPROACHING  factorgraph: the factor graph loses the station in
                            DOCK_APPROACH/DOCKING; apriltag: no tag for
                            dock_approach_tag_lost_timeout s in DOCK_APPROACH.
                            Turn/step search 1 m down, back, 1 m up from the
                            entry depth. Found: TRACKING -> HOLD (apriltag: tag
                            -> DOCK_APPROACH). Nothing found -> RETURN_HOME.
  KILL                      kill_topic, timeouts or depth limit: zero thrust.
                            resume_search_topic restarts the search.
  RETURN_HOME               return_home_topic: rise to the start depth, go back
                            to the start x/y/yaw and hold there. Home reached
                            (x/y/z/roll/pitch/yaw for return_home_hold_time)
                            -> returned_home = true.

Station pose: dock_pose_source "factorgraph" (race_auv_factorgraph dock_state)
or "apriltag" (dock_pose_topic composed with the EKF).

Control: PID setpoints to mvp_helm's bhv_direct_control (helm 'docking' state,
mvp_control 'teleop' mode: z/roll/pitch/yaw position, u/v speed). Same rules in
every state: x/y speed = clip(error / divisor, xy_max_speed) + current term
(dock_current_k); roll/pitch/yaw setpoints limited to rpy_rate_max_deg_s;
guidance-side integrals on z/roll/pitch/yaw; z kept between the surface limit
(start depth, min_depth) and the bottom limit (DVL altitude guard /
max_depth_from_start). x/y is held where the AUV is when a state starts.

Monitoring outputs: mission_state, desired/actual odometry, Z1/z2,
orientation_error_deg, raw_diff, dock point in odom.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

import tf2_ros
from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped
from mvp_msgs.msg import ControlProcess
from mvp_msgs.srv import ChangeState
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty, Float64MultiArray, String
from std_msgs.msg import Bool  # docking_accomplished
from std_srvs.srv import SetBool  # controller enable/disable for kill
from race_auv_msgs.msg import DockState  # factorgraph dock pose source

from . import frames
from .geometry_utils import (
    body_twist_to_odom_consistent,
    invert_euler_rate_transform,
    quaternion_error,
    quaternion_from_rpy,
    rotation_matrix_from_quaternion,
    rpy_from_quaternion,
    triangle_wave,
    wrap_to_pi,
    yaw_from_quaternion,
)


# Yaw offset (currently 0) composed onto the dock target's orientation in
# _compute_dock_tracking(), for a station-vs-AUV dock frame convention mismatch.
_DOCK_YAW_CORRECTION = quaternion_from_rpy(0.0, 0.0, 0.0 )
# math.pi / 2.0

class MissionState(Enum):
    SEARCH_DESCEND = 'SEARCH_DESCEND'
    SEARCH_TURN = 'SEARCH_TURN'
    HOLD = 'HOLD'
    # Phase 2. See _enter_dock_approach()/_tick_dock_approach().
    DOCK_APPROACH = 'DOCK_APPROACH'
    # Recovery search when the station pose is lost during the approach --
    # see _enter_search_while_approaching() and the module docstring.
    SEARCH_WHILE_APPROACHING = 'SEARCH_WHILE_APPROACHING'
    # Phase 3, automatic (auto_start_docking) or start_docking_topic.
    # See _enter_docking()/_tick_docking().
    DOCKING = 'DOCKING'
    # Renamed from ABORT -- now recoverable (see _on_resume_search()),
    # same spirit as mvp_helm's own 'kill' state: a universal safety stop
    # reachable from every other phase, but not necessarily final.
    KILL = 'KILL'
    # manual, from any state except KILL. Rise to the start
    # depth first, then move horizontally (and turn) to the start x/y/yaw,
    # then hold there. See _enter_return_home()/_tick_return_home().
    RETURN_HOME = 'RETURN_HOME'
    # docking accomplished (see _tick_docking()); keeps
    # holding at the dock. Publishes docking_accomplished_topic = true.
    DOCKED = 'DOCKED'
    # test step between HOLD and DOCK_APPROACH (only with
    # pre_approach_enabled): go straight down pre_approach_descend m from the
    # HOLD depth (x/y held), settle, then DOCK_APPROACH (z first, then x/y).
    PRE_APPROACH_DESCEND = 'PRE_APPROACH_DESCEND'


class SearchMissionNode(Node):

    def __init__(self) -> None:
        super().__init__('search_mission_node')

        # ---------------- Parameters ----------------
        self.declare_parameter('odom_frame', 'race_auv/odom')
        self.declare_parameter('base_frame', 'race_auv/base_link')
        self.declare_parameter('ekf_odom_topic', '/race_auv/odometry/filtered')
        self.declare_parameter('dock_pose_topic', '/race_station/dock_point/pose')
        self.declare_parameter('ekf_stale_timeout', 2.0)

        # where DOCK_APPROACH/DOCKING take the station dock
        # point from:
        #   "apriltag"    -- dock_pose_topic composed with the EKF, recorded
        #                    per detection (the original path, unchanged);
        #   "factorgraph" -- race_auv_factorgraph's drift-corrected estimate
        #                    (dock_state, fixed in factorgraph_frame),
        #                    converted to odom_frame through TF every tick.
        # Detection events (search -> HOLD, tag-lost timeouts) still come
        # from dock_pose_topic in both modes.
        self.declare_parameter('dock_pose_source', 'apriltag')
        self.declare_parameter(
            'factorgraph_dock_state_topic', '/race_auv/race_auv_factorgraph/dock_state')
        self.declare_parameter('factorgraph_frame', 'race_auv/odom_graph')
        # Monitoring: the factorgraph dock point in odom_frame, published
        # every tick in both modes (compare with dock_point_odom_topic).
        self.declare_parameter('factorgraph_dock_point_odom_topic', 'dock_point_odom_fg')

        # Monitoring only (phase 1 doesn't use this for control): the
        # fuser's dock_pose_topic measurement is base_link-relative; this
        # re-expresses it as auv_dock_frame-relative (station's dock point
        # relative to the AUV's *own* dock point, not its base_link) via a
        # static TF looked up once and cached, then republished for
        # monitoring in Foxglove/ros2 topic echo.
        self.declare_parameter('auv_dock_frame', 'race_auv/auv_dock_point')
        self.declare_parameter('tag_relative_pose_topic', 'tag_relative_pose')
        # Monitoring only: the station dock point's pose in odom
        # (EKF pose (+) the raw detection), republished every detection.
        self.declare_parameter('dock_point_odom_topic', 'dock_point_odom')

        # EKF yaw-drift correction: once HOLD first confirms, the station's
        # pose in odom is frozen as a trusted reference (dock_ref, "the
        # station is fixed"). Every detection after that, the AUV's
        # absolute pose is recomputed directly from dock_ref + the fresh
        # detection (bypassing the EKF's own possibly-drifted estimate)
        # and republished here for robot_localization to fuse as an
        # absolute-yaw correction (see pose1_config in
        # robot_localization_sim.yaml -- yaw only, x/y/z/roll/pitch left
        # to the existing sensors).
        self.declare_parameter('apriltag_absolute_pose_topic', 'apriltag_absolute_pose')
        self.declare_parameter('apriltag_absolute_yaw_covariance', 0.05)

        self.declare_parameter('search_descend_speed', 0.1)
        # Staircase descent: leg 0 targets search_first_descend_limit below
        # the start; leg k>=1 targets search_first_descend_limit +
        # k*search_descend_step, capped at search_max_depth (the leg whose
        # target lands on the cap is the last one -- no detection there
        # means KILL instead of another descend).
        self.declare_parameter('search_first_descend_limit', 1.0)
        self.declare_parameter('search_descend_step', 0.3)
        self.declare_parameter('search_max_depth', 3.0)
        self.declare_parameter('search_turn_rate_deg_s', 10.0)
        self.declare_parameter('tag_debounce_count', 10)
        self.declare_parameter('tag_detection_gap', 0.3)

        # Previous provisional-HOLD-lost-tag creep-back speed, as a fraction
        # of whichever rate was active on the axis being crept back on --
        # replaced by the reacquire-wobble params below. Unused.
        self.declare_parameter('hold_creep_fraction', 0.1)

        # HOLD's tag-reacquire search motion: if the tag hasn't been seen
        # for hold_lost_timeout seconds, wobble depth +-hold_reacquire_
        # z_amplitude and yaw +-hold_reacquire_yaw_amplitude_deg around the
        # pose that last saw the tag (both as slow triangle waves), until
        # the tag is seen again, then snap back to steady HOLD there.
        self.declare_parameter('hold_lost_timeout', 1.0)
        self.declare_parameter('hold_reacquire_z_amplitude', 0.3)
        self.declare_parameter('hold_reacquire_z_speed', 0.03)
        self.declare_parameter('hold_reacquire_yaw_amplitude_deg', 10.0)
        self.declare_parameter('hold_reacquire_yaw_rate_deg_s', 2.0)

        # Phase 2: approach the station. Desired = the station dock point's
        # pose in odom (same quantity as dock_point_odom_topic), position
        # offset up by dock_approach_hover_offset_z in plain odom Z (not
        # rotated through the dock's own local orientation -- avoids the
        # earlier dock-frame sign ambiguity entirely). Actual = the AUV's
        # own dock point pose in odom (EKF (+) dock_offset). z1 = (actual -
        # desired) / dock_z1_divisor while further than dock_near_threshold
        # away; once closer, z1 = the raw (undivided) difference instead --
        # full gain for the final approach. dot_p_d = (actual - desired) /
        # dock_velocity_divisor, always. beta = J^-1*(-H1*z1 + dot_p_d);
        # z2 = v_body - beta; Z1 = J^-1*z1. Once within dock_approach_pos_tol
        # of the hover point, freeze the target there for good ("stay
        # there") instead of continuing to re-derive it from the live
        # (unfiltered) detection every tick.
        self.declare_parameter('dock_approach_hover_offset_z', 2.0)
        self.declare_parameter('dock_z1_divisor', 10.0)
        self.declare_parameter('dock_velocity_divisor', 15.0)
        self.declare_parameter('dock_near_threshold', 0.2)
        self.declare_parameter('dock_approach_pos_tol', 0.1)
        # DOCKING step 2 -- once x and y (AUV dock-point
        # axes) are each within this, the PID pose setpoint becomes the
        # constant (frozen) dock point. See _tick_docking().
        self.declare_parameter('docking_near_tol', 0.05)
        # DOCK_APPROACH-only override for the z axis (DOCKING keeps using
        # dock_z1_divisor/dock_velocity_divisor uniformly for all axes).
        self.declare_parameter('dock_approach_z1_z_divisor', 20.0)
        self.declare_parameter('dock_approach_velocity_z_divisor', 30.0)
        # Test-only, temporary -- may be removed later: when true,
        # DOCK_APPROACH ignores every divisor above -- z1 = the raw
        # relative pose itself, dot_p_d = 0 for every axis.
        self.declare_parameter('dock_approach_test_raw_z1_zero_velocity', False)

        # Phase 3: docking (automatic or start_docking_topic) -- same law
        # as DOCK_APPROACH (_compute_dock_tracking(), same tolerance),
        # just targeting the dock point itself (z offset 0) instead of the
        # hover point. Its own separate divisor pair (decoupled from
        # DOCK_APPROACH's dock_z1_divisor/dock_velocity_divisor above) --
        # DOCKING also feeds this same divided-down z1 into the control
        # node's integral action (see docking_z1_divisor in
        # docking_control.yaml, which must be kept in sync with this one
        # by hand). start_docking_topic only does anything while in
        # DOCK_APPROACH; abort_docking_topic only does anything while in
        # DOCKING (goes back to DOCK_APPROACH, fresh).
        self.declare_parameter('docking_z1_divisor', 1.0)
        self.declare_parameter('docking_velocity_divisor', 5.0)
        self.declare_parameter('start_docking_topic', 'start_docking')
        self.declare_parameter('abort_docking_topic', 'abort_docking')

        # Manual HOLD -> DOCK_APPROACH (see _on_start_approach()).
        self.declare_parameter('start_approach_topic', 'start_approach')
        # true -> HOLD goes into DOCK_APPROACH on its own as
        # soon as a dock pose (dock_pose_source) is available; false -> wait
        # for start_approach_topic as before. start_approach still works.
        self.declare_parameter('auto_start_approach', False)
        # HOLD -> PRE_APPROACH_DESCEND -> DOCK_APPROACH (test:
        # start the approach from below the station). Straight down from the
        # HOLD depth by pre_approach_descend (m) at pre_approach_z_speed (m/s),
        # x/y held; once within pre_approach_z_tol (m) for
        # pre_approach_settle_time (s) -> DOCK_APPROACH. false = old behaviour.
        self.declare_parameter('pre_approach_enabled', False)
        # what ends the search. 'apriltag' (old): tag_debounce_count
        # detections in a row -> HOLD. 'factorgraph': only the factorgraph's
        # dock_state -- keep searching until TRACKING (station pose known), then
        # HOLD; while CANDIDATE the search turn slows to
        # search_turn_rate_candidate_deg_s (<= 0: unchanged).
        self.declare_parameter('hold_trigger', 'apriltag')
        self.declare_parameter('search_turn_rate_candidate_deg_s', 0.0)
        # even slower while a tag is actually in view (seen
        # within search_turn_tag_visible_window s), so gtsam gets more frames
        # before the tag leaves the camera. Still turning, for the view change
        # gtsam needs. factorgraph hold_trigger only. <= 0: unchanged.
        # Viewpoint probe: during a search turn, while the factor graph is
        # CANDIDATE and a tag is in view, stop turning and move z up/down
        # +-candidate_probe_z_amplitude at candidate_probe_z_speed around the
        # current depth -- the camera needs to move (not only rotate) for the
        # factor graph to resolve the station pose. Ends on TRACKING, when no
        # tag is seen for candidate_probe_tag_lost s, or after
        # candidate_probe_max_time s (then the turn continues, no new probe on
        # that leg). 0 amplitude = off.
        self.declare_parameter('candidate_probe_z_amplitude', 0.0)   # m
        self.declare_parameter('candidate_probe_z_speed', 0.03)      # m/s
        self.declare_parameter('candidate_probe_max_time', 30.0)     # s
        self.declare_parameter('candidate_probe_tag_lost', 2.0)      # s
        # Still CANDIDATE after a probe with a tag in view -> move
        # candidate_step_distance forward along the heading (the camera looks
        # at the tags) and probe again, at most candidate_max_steps times per
        # turn leg, and not when the tag is closer than candidate_min_tag_range
        # (raw tag range). A step ends within candidate_step_tol of its x/y
        # target or after candidate_step_timeout s. 0 steps = off.
        self.declare_parameter('candidate_step_distance', 0.3)       # m
        self.declare_parameter('candidate_max_steps', 0)
        self.declare_parameter('candidate_min_tag_range', 1.5)       # m
        self.declare_parameter('candidate_step_tol', 0.05)           # m
        self.declare_parameter('candidate_step_timeout', 20.0)       # s
        self.declare_parameter('search_turn_rate_tag_visible_deg_s', 0.0)
        self.declare_parameter('search_turn_tag_visible_window', 1.0)
        # HOLD at least this long (s) before auto_start_approach
        self.declare_parameter('hold_approach_delay', 0.0)
        # HOLD yaw = the AUV's actual yaw at the first
        # detection of the streak (true) instead of the turn setpoint (false).
        self.declare_parameter('hold_yaw_at_first_detection', False)
        # HOLD recovery -- no dock pose hold_recover_wait s
        # after HOLD -> sweep yaw +-hold_recover_amp_deg around the HOLD yaw at
        # hold_recover_rate_deg_s, paused while a tag was seen within
        # hold_recover_tag_pause s. 0 = off.
        self.declare_parameter('hold_recover_wait', 0.0)
        self.declare_parameter('hold_recover_amp_deg', 15.0)
        self.declare_parameter('hold_recover_rate_deg_s', 5.0)
        self.declare_parameter('hold_recover_tag_pause', 0.5)
        self.declare_parameter('pre_approach_descend', 2.0)
        # > 0 -> PRE_APPROACH_DESCEND goes to this absolute depth
        # (m below the surface, base_link) instead of pre_approach_descend below
        # the HOLD depth. Never goes up if already deeper. 0 = off.
        self.declare_parameter('pre_approach_target_depth', 0.0)
        self.declare_parameter('pre_approach_z_speed', 0.1)
        self.declare_parameter('pre_approach_z_tol', 0.05)
        self.declare_parameter('pre_approach_settle_time', 5.0)
        # Recovers from KILL back into SEARCH_DESCEND -- see
        # _on_resume_search().
        self.declare_parameter('resume_search_topic', 'resume_search')
        # manual emergency stop from any state -- see
        # _on_kill().
        self.declare_parameter('kill_topic', 'kill')
        # RETURN_HOME -- see _enter_return_home().
        self.declare_parameter('return_home_topic', 'return_home')
        self.declare_parameter('return_home_speed', 0.05)          # m/s, horizontal
        self.declare_parameter('return_home_z_speed', 0.03)        # m/s, rise
        self.declare_parameter('return_home_yaw_rate_deg_s', 2.0)  # deg/s
        self.declare_parameter('return_home_tol', 0.05)            # m, arrival
        self.declare_parameter('return_home_xy_gain', 0.2)         # 1/s, x/y pull
        # PID path x/y hold against currents. The helm's
        # 'teleop' mode controls u/v, not x/y, so u = v = 0 lets a current
        # push the AUV away. Search states/HOLD: desired x/y velocity =
        # xy_hold_gain*e + xy_hold_ki*int(e), e = hold x/y - EKF x/y,
        # capped at xy_max_speed. DOCK_APPROACH/DOCKING: dock_xy_ki*int(e)
        # added to the existing velocity setpoint. The integral lives here
        # because mvp_control zeroes its own u/v integral on every
        # setpoint change. See _xy_hold_velocity()/_publish_dock_pid_setpoint().
        self.declare_parameter('xy_hold_gain', 0.2)    # 1/s
        self.declare_parameter('xy_hold_ki', 0.02)     # 1/s^2
        self.declare_parameter('xy_max_speed', 0.1)    # m/s, also the integral limit
        self.declare_parameter('dock_xy_ki', 0.02)     # 1/s^2
        # dock_xy_ki integral only builds while the
        # horizontal error is below dock_xy_i_zone (m; <= 0: always), and its
        # push is capped at dock_xy_i_max (m/s; <= 0: xy_max_speed).
        self.declare_parameter('dock_xy_i_zone', 0.0)
        self.declare_parameter('dock_xy_i_max', 0.0)
        # current term for the x/y speed setpoint, learned
        # from the speed error (desired - measured, odom_graph axes):
        # c += dock_current_k * error * dt, capped at +-dock_current_max per
        # axis. 0 = off.
        self.declare_parameter('dock_current_k', 0.0)      # 1/s
        self.declare_parameter('dock_current_max', 0.15)   # m/s
        # One x/y speed law in every state (odom_graph axes):
        #   speed = clip(x/y error / divisor, xy_max_speed) + current term.
        # xy_divisor is used by search, HOLD, PRE_APPROACH_DESCEND,
        # SEARCH_WHILE_APPROACHING and RETURN_HOME; DOCK_APPROACH and DOCKING
        # use dock_velocity_divisor / docking_velocity_divisor. The current
        # term only learns while the speed is below the xy_max_speed cap.
        self.declare_parameter('xy_divisor', 5.0)          # s
        # Roll/pitch/yaw setpoints move toward their target at most this fast,
        # in every state. 0 = off.
        self.declare_parameter('rpy_rate_max_deg_s', 0.0)  # deg/s
        # Depth limits for every setpoint (base_link):
        # surface: never shallower than max(mission start depth, min_depth);
        # bottom (search, HOLD, PRE_APPROACH_DESCEND, SEARCH_WHILE_APPROACHING,
        # RETURN_HOME): never closer than min_altitude to the bottom, from the
        # DVL altitude (geometry_msgs/PointStamped, |point.z|). No altitude for
        # altitude_timeout s -> max_depth_from_start only. Not used in
        # DOCK_APPROACH/DOCKING/DOCKED (the DVL sees the station there).
        self.declare_parameter('min_depth', 0.2)           # m below the surface
        self.declare_parameter('altitude_topic', '/race_auv/dvl/altitude')
        self.declare_parameter('min_altitude', 0.0)        # m, 0 = off
        self.declare_parameter('altitude_timeout', 2.0)    # s
        # true -> one constant z setpoint per phase
        # (DOCK_APPROACH: hover point, DOCKING: dock point), set once at the
        # phase's first tick instead of the moving z carrot -- mvp_control
        # zeroes a DOF's integral whenever its setpoint changes.
        self.declare_parameter('dock_fixed_z', False)
        # same idea for roll/pitch/yaw -- one constant
        # orientation setpoint per phase (the target's), one switch per phase.
        self.declare_parameter('dock_approach_fixed_rpy', False)
        self.declare_parameter('docking_fixed_rpy', False)
        # guidance-side z integral for DOCK_APPROACH/DOCKING
        # (with dock_fixed_z). mvp_helm converts the odom_graph setpoint with
        # the factor graph's correction, which moves a few cm, so mvp_control's
        # z integral keeps getting zeroed. Instead the constant z setpoint is
        # offset by dock_z_ki*int(target z - AUV dock point z), limited to
        # +-dock_z_i_max. 0 = off.
        self.declare_parameter('dock_z_ki', 0.0)       # 1/s
        self.declare_parameter('dock_z_i_max', 0.4)    # m
        # same for pitch (with *_fixed_rpy): the constant
        # pitch setpoint is offset by dock_pitch_ki*int(pitch error), limited
        # to +-dock_pitch_i_max_deg. 0 = off.
        self.declare_parameter('dock_pitch_ki', 0.0)          # 1/s
        self.declare_parameter('dock_pitch_i_max_deg', 10.0)  # deg
        # DOCKING's PID setpoint aims this far below the
        # station dock point (m) so the AUV presses onto the station. 0 = off.
        self.declare_parameter('docking_z_extra_depth', 0.0)
        # ...but only once x and y (AUV dock-point axes) are
        # each within docking_press_xy_tol (m) -- line up first, then press.
        # Latched for the rest of DOCKING. <= 0: press from the start.
        self.declare_parameter('docking_press_xy_tol', 0.0)
        # DOCKING first waits docking_lineup_height (m) above
        # the dock point; "lined up" also needs z within docking_lineup_z_tol
        # (m) of that height. 0 = no line-up height.
        self.declare_parameter('docking_lineup_height', 0.0)
        self.declare_parameter('docking_lineup_z_tol', 0.03)
        # Stuck in DOCKING (e.g. sitting on the tags): for docking_stuck_time s
        # the z error stays above docking_stuck_z_err and does not shrink by
        # docking_stuck_progress, or roll/pitch error stays above
        # docking_stuck_tilt_deg. Recovery: move back/forward
        # +-docking_unstick_distance along the heading at the same z target
        # (a leg ends within docking_unstick_tol or after
        # docking_unstick_leg_timeout s) until the dock point drops
        # docking_unstick_free_drop and the tilt is back under the limit; then
        # descend at docking_unstick_descent_speed until a tag is seen (or the
        # line-up height), hold docking_unstick_settle s, re-center x/y
        # (docking_press_xy_tol) and continue DOCKING. Not freed after
        # docking_unstick_cycles back/forward cycles -> RETURN_HOME. 0 time = off.
        self.declare_parameter('docking_stuck_time', 0.0)             # s
        self.declare_parameter('docking_stuck_z_err', 0.15)           # m
        self.declare_parameter('docking_stuck_progress', 0.02)        # m
        self.declare_parameter('docking_stuck_tilt_deg', 8.0)         # deg
        self.declare_parameter('docking_unstick_distance', 0.2)       # m
        self.declare_parameter('docking_unstick_tol', 0.05)           # m
        self.declare_parameter('docking_unstick_leg_timeout', 20.0)   # s
        self.declare_parameter('docking_unstick_free_drop', 0.05)     # m
        self.declare_parameter('docking_unstick_cycles', 3)
        self.declare_parameter('docking_unstick_descent_speed', 0.03)  # m/s
        self.declare_parameter('docking_unstick_settle', 3.0)         # s
        # guidance-side yaw integral, same as dock_pitch_ki. 0 = off.
        self.declare_parameter('dock_yaw_ki', 0.0)            # 1/s
        self.declare_parameter('dock_yaw_i_max_deg', 10.0)    # deg
        # roll integral, same as dock_pitch_ki. 0 = off.
        self.declare_parameter('dock_roll_ki', 0.0)           # 1/s
        self.declare_parameter('dock_roll_i_max_deg', 10.0)   # deg
        # The z/roll/pitch/yaw integrals run in every state (mvp_control's own
        # integral restarts with every new setpoint). An axis's integral
        # pauses (keeps its value) while its target moves faster than this
        # (ramps, turns); slower changes keep integrating.
        self.declare_parameter('int_pause_z_rate', 0.01)          # m/s
        self.declare_parameter('int_pause_rpy_rate_deg_s', 1.0)   # deg/s
        # the guidance z integral (dock_z_ki) only builds while
        # |z error| < dock_z_i_zone (m), so it doesn't wind up during a long
        # descent. <= 0: always.
        self.declare_parameter('dock_z_i_zone', 0.0)
        # DOCK_APPROACH z first -- x/y held where the AUV dock
        # point was when DOCK_APPROACH started until z is within
        # dock_approach_z_first_tol (m) of the hover height, then x/y go to
        # the hover point.
        self.declare_parameter('dock_approach_z_first', False)
        self.declare_parameter('dock_approach_z_first_tol', 0.05)
        # separate tolerance above the hover height (m); the
        # one above is then used below it only. <= 0: same as below.
        self.declare_parameter('dock_approach_z_first_tol_above', 0.0)
        # DOCK_APPROACH x/y target slides to the hover point
        # at this speed (m/s) instead of jumping there. 0 = jump (old).
        self.declare_parameter('dock_approach_xy_ramp_speed', 0.0)
        # autonomous DOCK_APPROACH -> DOCKING once the AUV dock
        # point stays within auto_docking_xy_tol (x and y each, AUV dock-point
        # axes), auto_docking_z_tol and auto_docking_yaw_tol_deg of the hover
        # point continuously for auto_docking_hold_time s. start_docking_topic
        # still works.
        self.declare_parameter('auto_start_docking', False)
        self.declare_parameter('auto_docking_xy_tol', 0.25)        # m
        self.declare_parameter('auto_docking_z_tol', 0.05)         # m
        self.declare_parameter('auto_docking_yaw_tol_deg', 5.0)    # deg
        self.declare_parameter('auto_docking_hold_time', 60.0)     # s
        # the timer only resets after this long continuously
        # outside the tolerance (s); 0 = any tick outside resets it.
        self.declare_parameter('auto_docking_grace_time', 0.0)
        # mission-wide safety limits -- see
        # _check_mission_limits(). Times are from the mission start (first
        # arm); <= 0 disables that limit.
        self.declare_parameter('max_depth_from_start', 5.0)    # m below the start depth
        self.declare_parameter('max_depth_kill_margin', 0.2)   # m past it -> KILL
        self.declare_parameter('docking_timeout', 3600.0)      # s, KILL if not docked
        self.declare_parameter('mission_timeout', 10800.0)     # s, KILL in any state
        # docking accomplished -> DOCKED, see _tick_docking().
        self.declare_parameter('docked_pos_tol', 0.02)          # m, each of x/y/z
        self.declare_parameter('docked_yaw_tol_deg', 3.0)       # deg
        self.declare_parameter('docked_hold_time', 3.0)         # s, continuously inside
        # separate z tolerance (m; <= 0: docked_pos_tol) and
        # grace time (s; outside longer than this restarts the hold timer)
        self.declare_parameter('docked_z_tol', 0.0)
        self.declare_parameter('docked_grace_time', 0.0)
        self.declare_parameter('docking_accomplished_topic', 'docking_accomplished')
        # roll/pitch tolerances of the "reached" checks (every check uses
        # x, y, z, roll, pitch, yaw + hold time + grace time).
        self.declare_parameter('auto_docking_rp_tol_deg', 5.0)   # DOCK_APPROACH -> DOCKING
        self.declare_parameter('docked_rp_tol_deg', 3.0)         # DOCKING -> DOCKED
        # RETURN_HOME "home reached": x/y each within return_home_tol (AUV
        # axes), z, roll/pitch (target 0) and yaw within these, for
        # return_home_hold_time s (grace as docked_grace_time). Then logs,
        # publishes returned_home_topic = true and keeps holding.
        self.declare_parameter('return_home_z_tol', 0.10)        # m
        self.declare_parameter('return_home_yaw_tol_deg', 3.0)   # deg
        self.declare_parameter('return_home_rp_tol_deg', 3.0)    # deg
        self.declare_parameter('return_home_hold_time', 3.0)     # s
        self.declare_parameter('return_home_grace_time', 1.0)    # s
        self.declare_parameter('returned_home_topic', 'returned_home')

        # SEARCH_WHILE_APPROACHING (see _enter_search_while_approaching()).
        # Trigger: dock_pose_source 'factorgraph' -- the factor graph loses
        # the station (leaves TRACKING) during DOCK_APPROACH/DOCKING;
        # 'apriltag' -- no tag for dock_approach_tag_lost_timeout s in
        # DOCK_APPROACH. Same staircase as the search: turn, then 0.10 m legs
        # with a turn each down to max_depth_delta below the entry depth,
        # back to the entry depth, then legs up to max_depth_delta above it.
        # Found: factorgraph TRACKING -> HOLD / apriltag tag -> DOCK_APPROACH.
        # Nothing found -> RETURN_HOME.
        # Previous:
        # if the tag hasn't been seen for this many seconds while in
        # DOCK_APPROACH, switch into a recovery search -- the exact same
        # staircase logic as the original search (_tick_search_descend()/
        # _tick_search_turn()), just parameterized with a smaller step and
        # a cap measured from wherever this recovery started (not the
        # mission's original search_start_z). Tag reacquired at any point
        # (no debounce needed, unlike the initial search) -> straight back
        # to DOCK_APPROACH. Cap reached with nothing found -> KILL.
        self.declare_parameter('dock_approach_tag_lost_timeout', 180.0)
        self.declare_parameter('search_while_approaching_descend_step', 0.10)
        self.declare_parameter('search_while_approaching_max_depth_delta', 1.0)

        self.declare_parameter('publish_rate', 20.0)

        self._odom_frame = self.get_parameter('odom_frame').value
        self._base_frame = self.get_parameter('base_frame').value
        self._ekf_stale_timeout = float(self.get_parameter('ekf_stale_timeout').value)
        self._auv_dock_frame = self.get_parameter('auv_dock_frame').value
        # dock pose source (see the parameter above)
        self._dock_pose_source = str(self.get_parameter('dock_pose_source').value)
        if self._dock_pose_source not in ('apriltag', 'factorgraph'):
            raise ValueError(
                f"dock_pose_source must be 'apriltag' or 'factorgraph', "
                f"got '{self._dock_pose_source}'")
        self._fg_frame = str(self.get_parameter('factorgraph_frame').value)
        self._auto_start_approach = bool(self.get_parameter('auto_start_approach').value)
        # PRE_APPROACH_DESCEND (see pre_approach_enabled)
        self._pre_approach_enabled = bool(self.get_parameter('pre_approach_enabled').value)
        # HOLD yaw + recovery sweep (see hold_recover_wait)
        self._hold_yaw_at_first_detection = bool(
            self.get_parameter('hold_yaw_at_first_detection').value)
        self._tag_first_yaw: Optional[float] = None
        self._hold_recover_wait = float(self.get_parameter('hold_recover_wait').value)
        self._hold_recover_amp = math.radians(
            float(self.get_parameter('hold_recover_amp_deg').value))
        self._hold_recover_rate = math.radians(
            float(self.get_parameter('hold_recover_rate_deg_s').value))
        self._hold_recover_tag_pause = float(self.get_parameter('hold_recover_tag_pause').value)
        self._hold_entry_time: Optional[float] = None
        self._hold_recover_active = False
        self._hold_recover_offset = 0.0
        self._hold_recover_dir = 1.0
        self._hold_recover_last: Optional[float] = None
        self._pre_approach_descend = float(self.get_parameter('pre_approach_descend').value)
        # see pre_approach_target_depth
        self._pre_approach_target_depth = float(
            self.get_parameter('pre_approach_target_depth').value)
        self._pre_approach_z_speed = float(self.get_parameter('pre_approach_z_speed').value)
        self._pre_approach_z_tol = float(self.get_parameter('pre_approach_z_tol').value)
        self._pre_approach_settle_time = float(self.get_parameter('pre_approach_settle_time').value)
        self._pre_approach_start_z = 0.0
        self._pre_approach_target_z = 0.0
        self._pre_approach_start_time = 0.0
        self._pre_approach_in_since: Optional[float] = None
        self._pre_approach_z_int = 0.0  # see _tick_pre_approach_descend
        self._pre_approach_z_last_time: Optional[float] = None
        self._apriltag_absolute_yaw_covariance = float(
            self.get_parameter('apriltag_absolute_yaw_covariance').value)

        self._search_descend_speed = float(self.get_parameter('search_descend_speed').value)
        self._search_first_descend_limit = float(
            self.get_parameter('search_first_descend_limit').value)
        self._search_descend_step = float(self.get_parameter('search_descend_step').value)
        self._search_max_depth = float(self.get_parameter('search_max_depth').value)
        self._search_turn_rate = math.radians(
            float(self.get_parameter('search_turn_rate_deg_s').value))
        # gtsam-driven HOLD (see hold_trigger)
        self._hold_trigger = str(self.get_parameter('hold_trigger').value)
        self._search_turn_rate_candidate = math.radians(
            float(self.get_parameter('search_turn_rate_candidate_deg_s').value))
        # see search_turn_rate_tag_visible_deg_s
        self._search_turn_rate_tag_visible = math.radians(
            float(self.get_parameter('search_turn_rate_tag_visible_deg_s').value))
        self._search_turn_tag_visible_window = float(
            self.get_parameter('search_turn_tag_visible_window').value)
        # viewpoint probe (see candidate_probe_z_amplitude)
        self._probe_z_amp = float(self.get_parameter('candidate_probe_z_amplitude').value)
        self._probe_z_speed = float(self.get_parameter('candidate_probe_z_speed').value)
        self._probe_max_time = float(self.get_parameter('candidate_probe_max_time').value)
        self._probe_tag_lost = float(self.get_parameter('candidate_probe_tag_lost').value)
        self._probe_active = False
        self._probe_start = 0.0
        self._probe_center_z = 0.0
        self._probe_used_leg = False  # one probe per turn leg
        self._step_distance = float(self.get_parameter('candidate_step_distance').value)
        self._max_steps = int(self.get_parameter('candidate_max_steps').value)
        self._min_tag_range = float(self.get_parameter('candidate_min_tag_range').value)
        self._step_tol = float(self.get_parameter('candidate_step_tol').value)
        self._step_timeout = float(self.get_parameter('candidate_step_timeout').value)
        self._probe_stage = 'probe'   # 'probe' (z up/down) or 'step' (forward)
        self._probe_steps = 0
        self._step_start = 0.0
        self._hold_approach_delay = float(self.get_parameter('hold_approach_delay').value)
        self._fg_state: Optional[int] = None
        self._leg_turned = 0.0
        self._leg_turn_last: Optional[float] = None
        self._tag_debounce_count = int(self.get_parameter('tag_debounce_count').value)
        self._tag_detection_gap = float(self.get_parameter('tag_detection_gap').value)
        self._hold_creep_fraction = float(self.get_parameter('hold_creep_fraction').value)

        self._hold_lost_timeout = float(self.get_parameter('hold_lost_timeout').value)
        self._hold_reacquire_z_amplitude = float(
            self.get_parameter('hold_reacquire_z_amplitude').value)
        self._hold_reacquire_z_speed = float(self.get_parameter('hold_reacquire_z_speed').value)
        self._hold_reacquire_yaw_amplitude = math.radians(
            float(self.get_parameter('hold_reacquire_yaw_amplitude_deg').value))
        self._hold_reacquire_yaw_rate = math.radians(
            float(self.get_parameter('hold_reacquire_yaw_rate_deg_s').value))

        self._dock_approach_hover_offset_z = float(
            self.get_parameter('dock_approach_hover_offset_z').value)
        self._dock_z1_divisor = float(self.get_parameter('dock_z1_divisor').value)
        self._dock_velocity_divisor = float(self.get_parameter('dock_velocity_divisor').value)
        self._dock_near_threshold = float(self.get_parameter('dock_near_threshold').value)
        self._dock_approach_pos_tol = float(self.get_parameter('dock_approach_pos_tol').value)
        self._docking_near_tol = float(self.get_parameter('docking_near_tol').value)
        self._dock_approach_z1_z_divisor = float(
            self.get_parameter('dock_approach_z1_z_divisor').value)
        self._dock_approach_velocity_z_divisor = float(
            self.get_parameter('dock_approach_velocity_z_divisor').value)
        self._docking_z1_divisor = float(self.get_parameter('docking_z1_divisor').value)
        self._docking_velocity_divisor = float(
            self.get_parameter('docking_velocity_divisor').value)
        self._dock_approach_tag_lost_timeout = float(
            self.get_parameter('dock_approach_tag_lost_timeout').value)
        self._swa_descend_step = float(
            self.get_parameter('search_while_approaching_descend_step').value)
        self._swa_max_depth_delta = float(
            self.get_parameter('search_while_approaching_max_depth_delta').value)
        self._dock_approach_test_raw_z1_zero_velocity = bool(
            self.get_parameter('dock_approach_test_raw_z1_zero_velocity').value)

        # Z1/z2 tracking-error law (moved here from race_docking_control --
        # mission now computes the full backstepping error terms itself and
        # hands control just Z1/z2; H2 stays a control-package param).
        # Order: [x, y, z, roll, pitch, yaw].
        self.declare_parameter('h1_diag', [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        h1 = [float(v) for v in self.get_parameter('h1_diag').value]
        self._h1_pos = np.array(h1[0:3], dtype=float)
        self._h1_ang = np.array(h1[3:6], dtype=float)

        self._publish_rate = float(self.get_parameter('publish_rate').value)

        # ---------------- State ----------------
        self._phase = MissionState.SEARCH_DESCEND
        self._armed = False  # frozen entry point captured once EKF is available

        # Desired target, held/ramped depending on phase. roll/pitch (and
        # their rates) and vx/vy stay at 0 throughout phase 1/HOLD (see
        # module docstring assumption) -- only DOCK_ORIENT/DOCK_APPROACH
        # actually move them. This full 6-DOF set feeds both
        # _publish_desired() and _compute_and_publish_tracking_() uniformly
        # across every phase.
        self._target_x = 0.0
        self._target_y = 0.0
        self._target_z = 0.0
        self._target_roll = 0.0
        self._target_pitch = 0.0
        self._target_yaw = 0.0
        self._target_vx = 0.0
        self._target_vy = 0.0
        self._target_vz = 0.0     # feedforward desired twist for this tick
        self._target_roll_rate = 0.0
        self._target_pitch_rate = 0.0
        self._target_yaw_rate = 0.0
        # Unused by the current single-phase DOCK_APPROACH design (it uses
        # now_s only); was per-tick dt for the previous two-phase ramps.
        self._last_tick_time: Optional[float] = None

        self._search_start_z = 0.0   # absolute depth reference all leg targets are measured from
        self._leg_index = 0          # which descend leg we're on (0-based)
        self._descend_target_z = 0.0
        self._leg_entry_z = 0.0
        self._leg_entry_yaw = 0.0
        self._leg_entry_time = 0.0
        # Which descend/turn sub-step is current -- set by _start_descend_
        # leg()/_start_turn_leg() regardless of which profile is active;
        # needed because SEARCH_WHILE_APPROACHING (unlike the original
        # search) uses the *same* MissionState value for both its descend
        # and turn sub-legs, so _on_publish_timer() can't tell them apart
        # from self._phase alone.
        self._active_leg_kind = 'descend'
        # The staircase parameters _leg_target_depth()/_is_last_leg()/
        # _start_descend_leg()/_start_turn_leg()/_tick_search_turn()
        # actually read -- set to the original search's own values by
        # _setup_initial_search_profile() (called from _arm()), or
        # overwritten with the recovery search's own values by
        # _enter_search_while_approaching(). This is what lets the exact
        # same staircase logic serve both uses.
        self._active_search_start_z = 0.0
        self._active_search_first_limit = 0.0
        self._active_search_step = 0.0
        self._active_search_max_depth = 0.0
        self._active_search_phase = MissionState.SEARCH_DESCEND
        self._active_turn_phase = MissionState.SEARCH_TURN
        self._active_search_on_exhausted = None

        self._tag_streak = 0
        self._last_tag_time: Optional[float] = None

        # HOLD is "provisional" until tag_debounce_count consecutive
        # detections confirm it (see _tick_hold()): if the tag is lost
        # before that, creep back slowly on whichever single axis (z or
        # yaw) was active when HOLD was entered, in the *reverse* of that
        # motion's direction, at hold_creep_fraction of its speed -- so it
        # sweeps back through where it last saw the tag without
        # overshooting past it again. Once confirmed, the pose is frozen
        # for good; losing the tag after that no longer does anything.
        self._hold_axis = 'z'
        self._hold_confirmed = False
        self._hold_creeping = False
        self._hold_creep_start_time = 0.0
        self._hold_creep_start_value = 0.0

        # HOLD's tag-reacquire search motion (see _tick_hold()). *_center
        # is the pose that last saw the tag -- what the wobble is centered
        # on and what it snaps back to once the tag is seen again.
        self._hold_reacquiring = False
        self._hold_reacquire_start_time = 0.0
        self._hold_z_center = 0.0
        self._hold_yaw_center = 0.0

        # Phase 2 (DOCK_APPROACH) -- see _tick_dock_approach(). Once the
        # hover point is reached, frozen here for good ("stay there").
        self._dock_approach_reached = False
        self._dock_approach_frozen_pos: Optional[tuple[float, float, float]] = None
        self._dock_approach_frozen_quat: Optional[tuple[float, float, float, float]] = None

        # Phase 3 (DOCKING) -- see _tick_docking(). Same "stay there once
        # reached" pattern, independent of DOCK_APPROACH's own.
        self._docking_reached = False
        self._docking_frozen_pos: Optional[tuple[float, float, float]] = None
        self._docking_frozen_quat: Optional[tuple[float, float, float, float]] = None
        # DOCKING step 2 (x/y within docking_near_tol).
        self._docking_near = False
        self._docking_near_pos: Optional[tuple[float, float, float]] = None
        self._docking_near_quat: Optional[tuple[float, float, float, float]] = None

        self._ekf_pos: Optional[tuple[float, float, float]] = None
        self._ekf_quat: Optional[tuple[float, float, float, float]] = None
        self._ekf_linear_body: Optional[tuple[float, float, float]] = None
        self._ekf_angular_body: Optional[tuple[float, float, float]] = None
        self._ekf_last_time: Optional[float] = None

        # base_link -> auv_dock_frame static offset, looked up once via TF
        # and cached (it's a fixed URDF transform, never changes).
        self._dock_offset: Optional[
            tuple[tuple[float, float, float], tuple[float, float, float, float]]
        ] = None
        # Latest raw fuser detection (station's dock point relative to
        # base_link, exactly as published) -- used for tag_relative_pose
        # monitoring (see _publish_tag_relative_pose()).
        self._latest_dock_base_pos: Optional[tuple[float, float, float]] = None
        self._latest_dock_base_quat: Optional[tuple[float, float, float, float]] = None

        # Station dock point's pose in odom, recorded on every fresh
        # detection (see _publish_dock_point_odom()) and held at its last
        # value otherwise -- what DOCK_APPROACH/DOCKING read their target
        # from.
        self._dock_point_odom_pos: Optional[tuple[float, float, float]] = None
        self._dock_point_odom_quat: Optional[tuple[float, float, float, float]] = None

        # latest race_auv_factorgraph dock point, in
        # factorgraph_frame (valid only while its state is TRACKING), and
        # the latest odom_frame <- factorgraph_frame transform (kept so a
        # momentary TF miss doesn't drop the target).
        self._fg_dock_pos: Optional[tuple[float, float, float]] = None
        self._fg_dock_quat: Optional[tuple[float, float, float, float]] = None
        self._fg_T_odom: Optional[
            tuple[tuple[float, float, float], tuple[float, float, float, float]]
        ] = None

        # EKF yaw-drift correction reference (see _enter_hold() /
        # _publish_apriltag_absolute_pose()): the station's pose in odom,
        # frozen once at the first HOLD confirmation, never touched again.
        self._dock_ref_pos: Optional[tuple[float, float, float]] = None
        self._dock_ref_quat: Optional[tuple[float, float, float, float]] = None

        # ---------------- Pub/Sub ----------------
        self._desired_pub = self.create_publisher(Odometry, 'desired_odometry', 10)
        self._actual_pub = self.create_publisher(Odometry, 'actual_odometry', 10)
        self._tag_relative_pose_pub = self.create_publisher(
            PoseStamped, self.get_parameter('tag_relative_pose_topic').value, 10)
        # Same data as tag_relative_pose's orientation, just human/Foxglove
        # -readable: [roll_deg, pitch_deg, yaw_deg]. The quaternion in
        # tag_relative_pose is the complete/authoritative value; this is a
        # monitoring convenience only.
        self._tag_relative_rpy_pub = self.create_publisher(
            Float64MultiArray, 'tag_relative_rpy_deg', 10)
        self._dock_point_odom_pub = self.create_publisher(
            PoseStamped, self.get_parameter('dock_point_odom_topic').value, 10)
        self._apriltag_absolute_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            self.get_parameter('apriltag_absolute_pose_topic').value, 10)
        # Z1/z2 tracking-error law output: race_docking_control's only
        # tracking inputs now (it no longer computes z1/beta/z2 itself).
        # [x, y, z, roll, pitch, yaw].
        self._z1_pub = self.create_publisher(Float64MultiArray, 'Z1', 10)
        self._z2_pub = self.create_publisher(Float64MultiArray, 'z2', 10)
        # Monitoring only: the raw (unscaled, un-rotated) orientation
        # error -- actual - desired, in degrees [roll, pitch, yaw] --
        # straight from quaternion_error(), before Z1's R^T/T_theta^-1
        # rotation and (in _compute_dock_tracking()) before any divisor.
        # Published by both _compute_and_publish_tracking_() (search/
        # HOLD) and _compute_dock_tracking() (DOCK_APPROACH/DOCKING) --
        # active in every phase.
        self._orientation_error_deg_pub = self.create_publisher(
            Float64MultiArray, 'orientation_error_deg', 10)
        # Full-precision raw_diff (unscaled, un-rotated -- position in
        # metres, orientation in quaternion_error()'s raw radian-ish
        # units, same 6-vector orientation_error_deg is a degrees
        # conversion of). Consumed by docking_control_node's DOCKING-only
        # integral action -- see _compute_dock_tracking(). Only published
        # there (DOCK_APPROACH/DOCKING), unlike orientation_error_deg.
        self._raw_diff_pub = self.create_publisher(Float64MultiArray, 'raw_diff', 10)

        # PID-guidance test path -- feeds mvp_helm's
        # bhv_direct_control behavior (NOT controller/process/set_point
        # directly -- mvp_helm arbitrates per-DOF priority across all its
        # active behaviors, e.g. bhv_surfacing can override regardless of
        # what this mission requests; publishing straight to mvp_control
        # would bypass that entirely). Published in this node's own
        # natural odom/base_link frame -- bhv_direct_control transforms it
        # into mvp_helm's configured frame (world_ned/cg_link) itself via
        # TF, so no manual rotation is needed here. Entirely independent
        # of docking_control_node's own Z1/z2/raw_diff path above --
        # harmless (unused) whenever mvp_helm isn't running.
        self.declare_parameter(
            'direct_control_setpoint_topic',
            '/race_auv/mvp_helm/bhv_direct_control/desired_setpoints')
        self.declare_parameter('helm_change_state_service', '/race_auv/mvp_helm/change_state')
        self._direct_control_pub = self.create_publisher(
            ControlProcess, self.get_parameter('direct_control_setpoint_topic').value, 10)
        self._change_state_client = self.create_client(
            ChangeState, self.get_parameter('helm_change_state_service').value)
        self._helm_docking_state_requested = False
        # mvp_control's enable/disable service. KILL
        # disables the controller (zero thrust on its next loop) instead of
        # relying only on the helm 'kill' state, after which mvp_control
        # keeps following the last setpoint until its no-setpoint timeout.
        self.declare_parameter('controller_enable_service', '/race_auv/controller/set')
        self._controller_set_client = self.create_client(
            SetBool, self.get_parameter('controller_enable_service').value)
        # the frame mvp_control actually controls (its
        # "current" pose is this frame's pose in world_ned). mvp_helm's
        # bhv_direct_control applies only the world transform (odom ->
        # world_ned) to the setpoint's pose -- never the child-frame
        # rotation -- so the setpoint must already describe this frame.
        # See _publish_direct_control_setpoint().
        self.declare_parameter('control_child_frame', 'race_auv/cg_link')
        self._control_child_frame = self.get_parameter('control_child_frame').value
        self._control_child_offset = None  # cached base_link -> control_child_frame
        # PID target hold tolerances (DOCK_APPROACH/DOCKING)
        # -- see _publish_dock_pid_setpoint().
        self.declare_parameter('pid_target_pos_tol', 0.03)
        self.declare_parameter('pid_target_ang_tol_deg', 2.0)
        self._pid_target_pos_tol = float(self.get_parameter('pid_target_pos_tol').value)
        self._pid_target_ang_tol = math.radians(
            float(self.get_parameter('pid_target_ang_tol_deg').value))
        self._pid_held_target = None

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        state_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._state_pub = self.create_publisher(String, 'mission_state', state_qos)

        self._odom_sub = self.create_subscription(
            Odometry, self.get_parameter('ekf_odom_topic').value, self._on_odometry, 10,
        )
        self._dock_sub = self.create_subscription(
            PoseStamped, self.get_parameter('dock_pose_topic').value, self._on_dock_pose, 10,
        )
        # factorgraph dock pose (used for control only when
        # dock_pose_source == 'factorgraph'; monitored in both modes).
        self._fg_dock_sub = self.create_subscription(
            DockState, self.get_parameter('factorgraph_dock_state_topic').value,
            self._on_fg_dock_state, 10,
        )
        self._fg_dock_point_odom_pub = self.create_publisher(
            PoseStamped, self.get_parameter('factorgraph_dock_point_odom_topic').value, 10)
        # Manual triggers for phase 3 (DOCKING) -- see _on_start_docking()/
        # _on_abort_docking().
        self._start_docking_sub = self.create_subscription(
            Empty, self.get_parameter('start_docking_topic').value, self._on_start_docking, 10,
        )
        self._abort_docking_sub = self.create_subscription(
            Empty, self.get_parameter('abort_docking_topic').value, self._on_abort_docking, 10,
        )
        # Manual HOLD -> DOCK_APPROACH -- see _on_start_approach().
        self._start_approach_sub = self.create_subscription(
            Empty, self.get_parameter('start_approach_topic').value, self._on_start_approach, 10,
        )
        # KILL -> SEARCH_DESCEND, recoverable -- see _on_resume_search().
        self._resume_search_sub = self.create_subscription(
            Empty, self.get_parameter('resume_search_topic').value, self._on_resume_search, 10,
        )
        # any state -> KILL, manual emergency stop -- see
        # _on_kill().
        self._kill_sub = self.create_subscription(
            Empty, self.get_parameter('kill_topic').value, self._on_kill, 10,
        )
        # any state (except KILL) -> RETURN_HOME.
        self._return_home_speed = float(self.get_parameter('return_home_speed').value)
        self._return_home_z_speed = float(self.get_parameter('return_home_z_speed').value)
        self._return_home_yaw_rate = math.radians(
            float(self.get_parameter('return_home_yaw_rate_deg_s').value))
        self._return_home_tol = float(self.get_parameter('return_home_tol').value)
        self._return_home_xy_gain = float(self.get_parameter('return_home_xy_gain').value)
        self._home_pos = None   # (x, y, z) odom, saved in _arm()
        self._home_yaw = 0.0
        self._return_home_step = 'rise'   # 'rise' -> 'move' -> 'arrived'
        self._return_home_last_time = 0.0
        self._return_home_sub = self.create_subscription(
            Empty, self.get_parameter('return_home_topic').value, self._on_return_home, 10,
        )
        # x/y hold + safety limits (see the params above).
        self._xy_hold_gain = float(self.get_parameter('xy_hold_gain').value)
        self._xy_hold_ki = float(self.get_parameter('xy_hold_ki').value)
        self._xy_max_speed = float(self.get_parameter('xy_max_speed').value)
        self._dock_xy_ki = float(self.get_parameter('dock_xy_ki').value)
        self._dock_xy_i_zone = float(self.get_parameter('dock_xy_i_zone').value)
        self._dock_xy_i_max = float(self.get_parameter('dock_xy_i_max').value)
        self._max_depth_from_start = float(self.get_parameter('max_depth_from_start').value)
        self._max_depth_kill_margin = float(self.get_parameter('max_depth_kill_margin').value)
        self._docking_timeout = float(self.get_parameter('docking_timeout').value)
        self._mission_timeout = float(self.get_parameter('mission_timeout').value)
        self._xy_hold_int = np.zeros(2)
        self._xy_hold_last_time: Optional[float] = None
        self._dock_xy_int = np.zeros(2)
        self._dock_xy_last_time: Optional[float] = None
        # current term (see dock_current_k), kept across phases
        self._dock_current_k = float(self.get_parameter('dock_current_k').value)
        self._dock_current_max = float(self.get_parameter('dock_current_max').value)
        self._dock_current = np.zeros(2)
        self._dock_current_last_time: Optional[float] = None
        # one x/y law, rpy rate limit, depth limits (see the params above)
        self._xy_divisor = float(self.get_parameter('xy_divisor').value)
        self._rpy_rate_max = math.radians(float(self.get_parameter('rpy_rate_max_deg_s').value))
        self._rpy_ramped: Optional[np.ndarray] = None  # last sent rpy (control_child_frame)
        self._rpy_ramp_last_time: Optional[float] = None
        self._rpy_group_last: Optional[str] = None  # state group of the last ramp tick
        self._min_depth = float(self.get_parameter('min_depth').value)
        self._min_altitude = float(self.get_parameter('min_altitude').value)
        self._altitude_timeout = float(self.get_parameter('altitude_timeout').value)
        self._altitude: Optional[float] = None
        self._altitude_time: Optional[float] = None
        self._altitude_sub = self.create_subscription(
            PointStamped, self.get_parameter('altitude_topic').value, self._on_altitude, 10)
        # integrals restart when the state group changes (see _int_group())
        self._int_group_last: Optional[str] = None
        # SEARCH_WHILE_APPROACHING stage: 'down' -> 'return' -> 'up'
        self._swa_stage = 'down'
        self._swa_entry_z = 0.0
        self._search_dir = 1.0      # +1 legs go down, -1 legs go up
        self._leg_at_limit = False  # leg target clipped by a depth limit
        self._return_home_ff = np.zeros(2)  # RETURN_HOME target speed (odom)
        # constant z setpoint (see dock_fixed_z)
        self._dock_fixed_z = bool(self.get_parameter('dock_fixed_z').value)
        # constant roll/pitch/yaw setpoint (see dock_approach_fixed_rpy)
        self._dock_approach_fixed_rpy = bool(self.get_parameter('dock_approach_fixed_rpy').value)
        self._docking_fixed_rpy = bool(self.get_parameter('docking_fixed_rpy').value)
        # Previous: now holds the whole target pose (position, rpy)
        # self._dock_fixed_child_z: Optional[tuple[float, float, float]] = None
        self._dock_fixed_child_z = None  # ((x, y, z), (roll, pitch, yaw))
        # guidance-side z integral (see dock_z_ki)
        self._dock_z_ki = float(self.get_parameter('dock_z_ki').value)
        self._dock_z_i_max = float(self.get_parameter('dock_z_i_max').value)
        self._dock_z_int = 0.0
        self._dock_z_last_time: Optional[float] = None
        # guidance-side pitch integral (see dock_pitch_ki)
        self._dock_pitch_ki = float(self.get_parameter('dock_pitch_ki').value)
        self._dock_pitch_i_max = math.radians(
            float(self.get_parameter('dock_pitch_i_max_deg').value))
        self._dock_pitch_int = 0.0
        self._dock_pitch_last_time: Optional[float] = None
        # see docking_z_extra_depth
        self._docking_z_extra_depth = float(self.get_parameter('docking_z_extra_depth').value)
        # press after lining up, z integral zone, z first,
        # autonomous docking start (see the params above)
        self._docking_press_xy_tol = float(self.get_parameter('docking_press_xy_tol').value)
        self._docking_pressing = False
        # line-up height + yaw integral (see the params above)
        self._docking_lineup_height = float(self.get_parameter('docking_lineup_height').value)
        self._docking_lineup_z_tol = float(self.get_parameter('docking_lineup_z_tol').value)
        self._dock_yaw_ki = float(self.get_parameter('dock_yaw_ki').value)
        self._dock_yaw_i_max = math.radians(float(self.get_parameter('dock_yaw_i_max_deg').value))
        self._dock_yaw_int = 0.0
        self._dock_yaw_last_time: Optional[float] = None
        # roll integral (see dock_roll_ki)
        self._dock_roll_ki = float(self.get_parameter('dock_roll_ki').value)
        self._dock_roll_i_max = math.radians(
            float(self.get_parameter('dock_roll_i_max_deg').value))
        self._dock_roll_int = 0.0
        self._dock_roll_last_time: Optional[float] = None
        self._int_pause_z_rate = float(self.get_parameter('int_pause_z_rate').value)
        self._int_pause_rpy_rate = math.radians(
            float(self.get_parameter('int_pause_rpy_rate_deg_s').value))
        self._int_prev_z: Optional[float] = None       # last target z (before the offset)
        self._int_prev_rpy: Optional[np.ndarray] = None
        self._int_last_time: Optional[float] = None
        self._dock_z_i_zone =float(self.get_parameter('dock_z_i_zone').value)
        self._dock_approach_z_first = bool(self.get_parameter('dock_approach_z_first').value)
        self._dock_approach_z_first_tol = float(
            self.get_parameter('dock_approach_z_first_tol').value)
        _tol_above = float(self.get_parameter('dock_approach_z_first_tol_above').value)
        self._dock_approach_z_first_tol_above = (
            _tol_above if _tol_above > 0.0 else self._dock_approach_z_first_tol)
        self._dock_approach_hold_xy: Optional[tuple[float, float]] = None
        self._dock_approach_z_done = False
        # x/y ramp (see dock_approach_xy_ramp_speed)
        self._dock_approach_xy_ramp_speed = float(
            self.get_parameter('dock_approach_xy_ramp_speed').value)
        self._dock_approach_ramp_xy: Optional[np.ndarray] = None
        self._dock_approach_ramp_last: Optional[float] = None
        self._dock_approach_ramp_done = False
        self._dock_xy_ff: Optional[np.ndarray] = None
        self._auto_start_docking = bool(self.get_parameter('auto_start_docking').value)
        self._auto_docking_xy_tol = float(self.get_parameter('auto_docking_xy_tol').value)
        self._auto_docking_z_tol = float(self.get_parameter('auto_docking_z_tol').value)
        self._auto_docking_yaw_tol = math.radians(
            float(self.get_parameter('auto_docking_yaw_tol_deg').value))
        self._auto_docking_hold_time = float(self.get_parameter('auto_docking_hold_time').value)
        self._auto_dock_since: Optional[float] = None
        # see auto_docking_grace_time
        self._auto_docking_grace_time = float(self.get_parameter('auto_docking_grace_time').value)
        self._auto_dock_out_since: Optional[float] = None
        self._mission_start_time: Optional[float] = None  # first _arm(), never reset
        self._mission_start_z: Optional[float] = None
        # Previous: the docking-accomplished check exists now
        # # Set by the docking-accomplished check (not added yet) -- until
        # # then docking_timeout always fires.
        # set when DOCKED is reached (stops docking_timeout)
        self._docking_accomplished = False
        self._docked_pos_tol = float(self.get_parameter('docked_pos_tol').value)
        self._docked_yaw_tol = math.radians(float(self.get_parameter('docked_yaw_tol_deg').value))
        self._docked_hold_time = float(self.get_parameter('docked_hold_time').value)
        self._docked_since: Optional[float] = None
        # see docked_z_tol / docked_grace_time
        self._docked_z_tol = float(self.get_parameter('docked_z_tol').value)
        self._docked_grace_time = float(self.get_parameter('docked_grace_time').value)
        self._docked_out_since: Optional[float] = None
        # Latched, so anyone subscribing later still gets the last value.
        self._docking_accomplished_pub = self.create_publisher(
            Bool, self.get_parameter('docking_accomplished_topic').value,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        _init_msg = Bool()
        _init_msg.data = False
        self._docking_accomplished_pub.publish(_init_msg)
        # roll/pitch in the reached checks, RETURN_HOME "home reached"
        self._auto_docking_rp_tol = math.radians(
            float(self.get_parameter('auto_docking_rp_tol_deg').value))
        self._docked_rp_tol = math.radians(float(self.get_parameter('docked_rp_tol_deg').value))
        # stuck detection + recovery in DOCKING (see docking_stuck_time)
        self._stuck_time = float(self.get_parameter('docking_stuck_time').value)
        self._stuck_z_err = float(self.get_parameter('docking_stuck_z_err').value)
        self._stuck_progress = float(self.get_parameter('docking_stuck_progress').value)
        self._stuck_tilt = math.radians(float(self.get_parameter('docking_stuck_tilt_deg').value))
        self._unstick_dist = float(self.get_parameter('docking_unstick_distance').value)
        self._unstick_tol = float(self.get_parameter('docking_unstick_tol').value)
        self._unstick_leg_timeout = float(self.get_parameter('docking_unstick_leg_timeout').value)
        self._unstick_free_drop = float(self.get_parameter('docking_unstick_free_drop').value)
        self._unstick_cycles_max = int(self.get_parameter('docking_unstick_cycles').value)
        self._unstick_descent_speed = float(
            self.get_parameter('docking_unstick_descent_speed').value)
        self._unstick_settle = float(self.get_parameter('docking_unstick_settle').value)
        self._reset_unstick()
        self._return_home_z_tol = float(self.get_parameter('return_home_z_tol').value)
        self._return_home_yaw_tol = math.radians(
            float(self.get_parameter('return_home_yaw_tol_deg').value))
        self._return_home_rp_tol = math.radians(
            float(self.get_parameter('return_home_rp_tol_deg').value))
        self._return_home_hold_time = float(self.get_parameter('return_home_hold_time').value)
        self._return_home_grace_time = float(self.get_parameter('return_home_grace_time').value)
        self._home_since: Optional[float] = None
        self._home_out_since: Optional[float] = None
        self._returned_home_pub = self.create_publisher(
            Bool, self.get_parameter('returned_home_topic').value,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._publish_returned_home(False)

        # ---------------- Timer ----------------
        self._node_start_time = self._now_seconds()
        self._publish_timer = self.create_timer(1.0 / self._publish_rate, self._on_publish_timer)

        self._publish_state()
        self.get_logger().info(
            f"Search mission started: odom_frame={self._odom_frame}, phase={self._phase.value}"
        )

    # ------------------------------------------------------------------ time

    def _now_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # -------------------------------------------------------------- callbacks

    def _on_odometry(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._ekf_pos = (p.x, p.y, p.z)
        self._ekf_quat = (q.x, q.y, q.z, q.w)
        lv = msg.twist.twist.linear
        av = msg.twist.twist.angular
        self._ekf_linear_body = (lv.x, lv.y, lv.z)
        self._ekf_angular_body = (av.x, av.y, av.z)
        self._ekf_last_time = self._now_seconds()

    def _on_altitude(self, msg: PointStamped) -> None:
        """DVL altitude (distance to the bottom). 0 / invalid -> ignored."""
        alt = abs(float(msg.point.z))
        if alt > 0.0 and math.isfinite(alt):
            self._altitude = alt
            self._altitude_time = self._now_seconds()

    def _on_dock_pose(self, msg: PoseStamped) -> None:
        # Monitoring only: republish the dock-to-dock relative pose (not
        # used for control in this phase, presence/timing is all that
        # matters for the state machine below).
        self._publish_tag_relative_pose(msg)

        p = msg.pose.position
        q = msg.pose.orientation
        self._latest_dock_base_pos = (p.x, p.y, p.z)
        self._latest_dock_base_quat = (q.x, q.y, q.z, q.w)
        self._publish_dock_point_odom()
        self._publish_apriltag_absolute_pose()

        now_s = self._now_seconds()
        if self._last_tag_time is not None and (now_s - self._last_tag_time) > self._tag_detection_gap:
            self._tag_streak = 0
        self._tag_streak += 1
        self._last_tag_time = now_s
        # AUV's actual yaw at the first detection of this
        # streak (see hold_yaw_at_first_detection)
        if self._tag_streak == 1 and self._ekf_quat is not None:
            self._tag_first_yaw = yaw_from_quaternion(*self._ekf_quat)

        self.get_logger().info(
            f"Tag detected ({self._tag_streak}/{self._tag_debounce_count} consecutive)"
        )

        # SEARCH_WHILE_APPROACHING: reacquisition is immediate, no
        # debounce needed (unlike the initial search's -> HOLD path) --
        # we already trust the existing dock-point estimate, this is just
        # resuming it.
        # Previous: in both modes
        # if self._phase == MissionState.SEARCH_WHILE_APPROACHING:
        # factorgraph mode: SEARCH_WHILE_APPROACHING ends on TRACKING (-> HOLD)
        if (self._phase == MissionState.SEARCH_WHILE_APPROACHING
                and self._dock_pose_source == 'apriltag'):
            self.get_logger().info("Tag reacquired during SEARCH_WHILE_APPROACHING -> DOCK_APPROACH")
            self._enter_dock_approach()
            return

        # apriltag hold_trigger: HOLD only after tag_debounce_count detections
        # in a row (the old "first detection" version is kept below, commented).
        if self._tag_streak < self._tag_debounce_count:
            return
        # elif self._phase == MissionState.HOLD and not self._hold_confirmed:
        #     if self._tag_streak >= self._tag_debounce_count:
        #         self._hold_confirmed = True
        #         self._hold_creeping = False
        #         self.get_logger().info(
        #             f"HOLD pose confirmed/fixed after {self._tag_streak} consecutive detections"
        #         )
        # Previous: with hold_trigger 'factorgraph' HOLD comes from
        # the factorgraph's TRACKING instead (see _on_timer)
        # if self._phase in (MissionState.SEARCH_DESCEND, MissionState.SEARCH_TURN):
        #     self._enter_hold()
        if (self._hold_trigger == 'apriltag'
                and self._phase in (MissionState.SEARCH_DESCEND, MissionState.SEARCH_TURN)):
            self._enter_hold()

    # ------------------------------------------------------------- monitoring

    def _ensure_dock_offset(self) -> bool:
        """Look up (once, then cache forever -- it's a fixed URDF transform)
        base_link -> auv_dock_frame.
        """
        if self._dock_offset is not None:
            return True
        try:
            tf = self._tf_buffer.lookup_transform(
                self._base_frame, self._auv_dock_frame, rclpy.time.Time(),
            )
        except Exception:
            return False
        t = tf.transform.translation
        q = tf.transform.rotation
        self._dock_offset = ((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
        self.get_logger().info(
            f"Resolved {self._base_frame} -> {self._auv_dock_frame}: "
            f"translation=[{t.x:+.3f}, {t.y:+.3f}, {t.z:+.3f}]"
        )
        return True

    def _ensure_control_child_offset(self) -> bool:
        """look up (once, then cache -- fixed URDF
        transform) base_link -> control_child_frame (mvp_control's
        controlled frame, cg_link).
        """
        if self._control_child_offset is not None:
            return True
        try:
            tf = self._tf_buffer.lookup_transform(
                self._base_frame, self._control_child_frame, rclpy.time.Time(),
            )
        except Exception:
            return False
        t = tf.transform.translation
        q = tf.transform.rotation
        self._control_child_offset = ((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
        self.get_logger().info(
            f"Resolved {self._base_frame} -> {self._control_child_frame} (PID setpoint frame)")
        return True

    def _publish_tag_relative_pose(self, msg: PoseStamped) -> None:
        if not self._ensure_dock_offset():
            return
        dock_to_base = frames.invert(*self._dock_offset)
        p = msg.pose.position
        q = msg.pose.orientation
        pos, quat = frames.compose(*dock_to_base, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))

        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self._auv_dock_frame
        out.pose.position.x = float(pos[0])
        out.pose.position.y = float(pos[1])
        out.pose.position.z = float(pos[2])
        out.pose.orientation.x = quat[0]
        out.pose.orientation.y = quat[1]
        out.pose.orientation.z = quat[2]
        out.pose.orientation.w = quat[3]
        self._tag_relative_pose_pub.publish(out)

        roll, pitch, yaw = rpy_from_quaternion(*quat)
        rpy_msg = Float64MultiArray()
        rpy_msg.data = [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]
        self._tag_relative_rpy_pub.publish(rpy_msg)

    def _publish_dock_point_odom(self) -> None:
        """The station dock point's pose in odom -- EKF pose (+) the raw
        detection, composed fresh from whichever detection just arrived
        and *recorded* here (self._dock_point_odom_pos/quat) as the
        current best estimate. Not filtered/smoothed. Also the single
        source DOCK_APPROACH/DOCKING read their target from -- see
        _tick_dock_approach()/_tick_docking() -- so that once the tag is
        lost, they hold the *last recorded* value instead of continuing
        to recompute it from the (still-moving) live EKF pose combined
        with stale detection data.
        """
        if self._ekf_pos is None or self._ekf_quat is None:
            return
        pos, quat = frames.compose(
            self._ekf_pos, self._ekf_quat,
            self._latest_dock_base_pos, self._latest_dock_base_quat,
        )
        self._dock_point_odom_pos = pos
        self._dock_point_odom_quat = quat
        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self._odom_frame
        out.pose.position.x = float(pos[0])
        out.pose.position.y = float(pos[1])
        out.pose.position.z = float(pos[2])
        out.pose.orientation.x = quat[0]
        out.pose.orientation.y = quat[1]
        out.pose.orientation.z = quat[2]
        out.pose.orientation.w = quat[3]
        self._dock_point_odom_pub.publish(out)

    def _publish_apriltag_absolute_pose(self) -> None:
        """EKF yaw-drift correction: the AUV's absolute pose in odom,
        computed from the frozen dock_ref reference (+) the fresh
        detection -- bypassing the EKF's own current (possibly-drifted)
        estimate entirely. Only published once dock_ref exists (i.e.
        after HOLD has confirmed at least once). robot_localization fuses
        only the yaw component (pose1_config in
        robot_localization_sim.yaml) -- x/y/z/roll/pitch covariances here
        are set large so they're effectively ignored even if config ever
        changes to include them.
        """
        if self._dock_ref_pos is None or self._latest_dock_base_pos is None:
            return
        pos, quat = frames.compose(
            self._dock_ref_pos, self._dock_ref_quat,
            *frames.invert(self._latest_dock_base_pos, self._latest_dock_base_quat),
        )
        out = PoseWithCovarianceStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self._odom_frame
        out.pose.pose.position.x = float(pos[0])
        out.pose.pose.position.y = float(pos[1])
        out.pose.pose.position.z = float(pos[2])
        out.pose.pose.orientation.x = quat[0]
        out.pose.pose.orientation.y = quat[1]
        out.pose.pose.orientation.z = quat[2]
        out.pose.pose.orientation.w = quat[3]
        cov = [0.0] * 36
        large = 1.0e6
        for i in range(5):  # x, y, z, roll, pitch
            cov[i * 6 + i] = large
        cov[5 * 6 + 5] = self._apriltag_absolute_yaw_covariance  # yaw
        out.pose.covariance = cov
        self._apriltag_absolute_pose_pub.publish(out)

    # ------------------------------------------- dock pose source

    def _on_fg_dock_state(self, msg: DockState) -> None:
        """race_auv_factorgraph's dock point (factorgraph_frame). Valid only
        while TRACKING; anything else (e.g. NO_STATION after a node
        restart, which starts a new factorgraph_frame) drops it.
        """
        # keep the state (hold_trigger 'factorgraph'), log changes
        if self._fg_state != int(msg.state):
            names = {DockState.NO_STATION: 'NO_STATION', DockState.CANDIDATE: 'CANDIDATE',
                     DockState.TRACKING: 'TRACKING'}
            self.get_logger().info(
                f"factorgraph dock_state: {names.get(self._fg_state, self._fg_state)} -> "
                f"{names.get(int(msg.state), int(msg.state))}")
        self._fg_state = int(msg.state)
        if msg.state == DockState.TRACKING:
            p = msg.dock.pose.position
            q = msg.dock.pose.orientation
            self._fg_dock_pos = (p.x, p.y, p.z)
            self._fg_dock_quat = (q.x, q.y, q.z, q.w)
        else:
            self._fg_dock_pos = None
            self._fg_dock_quat = None

    def _fg_to_odom(self):
        """odom_frame <- factorgraph_frame (latest TF; the last good one if
        the lookup fails right now; None if never available).
        """
        try:
            tf = self._tf_buffer.lookup_transform(
                self._odom_frame, self._fg_frame, rclpy.time.Time())
            t = tf.transform.translation
            q = tf.transform.rotation
            self._fg_T_odom = ((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
        except Exception:
            pass
        return self._fg_T_odom

    def _fg_dock_point_odom(self):
        """The factorgraph dock point in odom_frame, or None."""
        if self._fg_dock_pos is None:
            return None
        T = self._fg_to_odom()
        if T is None:
            return None
        return frames.compose(*T, self._fg_dock_pos, self._fg_dock_quat)

    def _dock_target_odom(self):
        """Station dock point in odom_frame from dock_pose_source, or None."""
        if self._dock_pose_source == 'apriltag':
            if self._dock_point_odom_pos is None:
                return None
            return self._dock_point_odom_pos, self._dock_point_odom_quat
        target = self._fg_dock_point_odom()
        if target is None:
            self.get_logger().warn(
                "dock_pose_source=factorgraph: no dock pose yet (factorgraph not "
                "TRACKING, or no odom -> odom_graph TF)", throttle_duration_sec=2.0)
        return target

    def _freeze_target(self, pos, quat):
        """Store a frozen target in the source's own frame: odom_frame for
        'apriltag' (as before), factorgraph_frame for 'factorgraph' -- the
        station is fixed there, so the frozen target doesn't slide with
        the EKF's drift. Undo with _thaw_target().
        """
        pos = tuple(float(v) for v in pos)
        if self._dock_pose_source == 'apriltag':
            return pos, quat
        T = self._fg_to_odom()
        if T is None:  # can't happen once a factorgraph target was used
            return pos, quat
        p, q = frames.compose(*frames.invert(*T), pos, quat)
        return tuple(float(v) for v in p), q

    def _thaw_target(self, pos, quat):
        """A target stored by _freeze_target() -> odom_frame, or None."""
        if self._dock_pose_source == 'apriltag':
            return np.asarray(pos, dtype=float), quat
        T = self._fg_to_odom()
        if T is None:
            return None
        p, q = frames.compose(*T, pos, quat)
        return np.asarray(p, dtype=float), q

    def _publish_fg_dock_point_odom(self) -> None:
        """Monitoring: the factorgraph dock point in odom_frame (both modes)."""
        target = self._fg_dock_point_odom()
        if target is None:
            return
        pos, quat = target
        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self._odom_frame
        out.pose.position.x = float(pos[0])
        out.pose.position.y = float(pos[1])
        out.pose.position.z = float(pos[2])
        out.pose.orientation.x = float(quat[0])
        out.pose.orientation.y = float(quat[1])
        out.pose.orientation.z = float(quat[2])
        out.pose.orientation.w = float(quat[3])
        self._fg_dock_point_odom_pub.publish(out)

    # ------------------------------------------------------------ transitions

    def _arm(self, now_s: float) -> None:
        """Freeze x/y/yaw, record the absolute depth reference all leg
        targets are measured from, and start the first SEARCH_DESCEND leg
        -- all from wherever the AUV is the moment the first EKF sample
        arrives.
        """
        self._target_x = self._ekf_pos[0]
        self._target_y = self._ekf_pos[1]
        self._target_yaw = yaw_from_quaternion(*self._ekf_quat)
        self._search_start_z = self._ekf_pos[2]
        # start point for RETURN_HOME
        self._home_pos = (float(self._ekf_pos[0]), float(self._ekf_pos[1]),
                          float(self._ekf_pos[2]))
        self._home_yaw = self._target_yaw
        # RETURN_HOME sets x/y velocity; search never does
        self._target_vx = 0.0
        self._target_vy = 0.0
        # mission start (time + depth) for the safety
        # limits -- recorded once, not again on resume_search.
        if self._mission_start_time is None:
            self._mission_start_time = now_s
            self._mission_start_z = float(self._ekf_pos[2])
            self.get_logger().info(
                f"Mission start: depth limit {self._max_depth_from_start:.1f} m below "
                f"z={self._mission_start_z:.2f}, docking timeout {self._docking_timeout:.0f} s, "
                f"mission timeout {self._mission_timeout:.0f} s")
        self._xy_hold_int = np.zeros(2)
        self._xy_hold_last_time = None
        # z/roll/pitch/yaw integrals restart only at start / resume_search
        self._dock_z_int = 0.0
        self._dock_roll_int = 0.0
        self._dock_pitch_int = 0.0
        self._dock_yaw_int = 0.0
        self.get_logger().info(
            f"Home (start point) saved: ({self._home_pos[0]:.2f}, {self._home_pos[1]:.2f}, "
            f"{self._home_pos[2]:.2f}, yaw={math.degrees(self._home_yaw):.1f} deg)")
        self._leg_index = 0
        self._setup_initial_search_profile()
        self._start_descend_leg(now_s)
        self._armed = True

    def _setup_initial_search_profile(self) -> None:
        """(Re)point the shared staircase logic (_leg_target_depth()/
        _is_last_leg()/_start_descend_leg()/_start_turn_leg()/
        _tick_search_turn()) at the original search's own parameters --
        see _enter_search_while_approaching() for the other profile these
        same functions can be pointed at. Called from _arm() and from
        _on_resume_search() (via _arm() again)."""
        self._active_search_start_z = self._search_start_z
        self._active_search_first_limit = self._search_first_descend_limit
        self._active_search_step = self._search_descend_step
        self._active_search_max_depth = self._search_max_depth
        self._active_search_phase = MissionState.SEARCH_DESCEND
        self._active_turn_phase = MissionState.SEARCH_TURN
        self._search_dir = 1.0  # legs go down
        # Previous: same message for both hold triggers
        # self._active_search_on_exhausted = lambda: self._enter_kill(
        #     f"reached search_max_depth ({self._search_max_depth:.2f} m) "
        #     f"without a tag detection"
        # )
        self._active_search_on_exhausted = lambda: self._enter_kill(
            f"reached search_max_depth ({self._search_max_depth:.2f} m) without "
            + ("the station confirmed (factor graph TRACKING)"
               if self._hold_trigger == 'factorgraph' else "a tag detection"))

    def _leg_target_depth(self, leg_index: int) -> float:
        """Absolute depth (metres below _active_search_start_z) this leg
        descends to -- shared by the original search and
        SEARCH_WHILE_APPROACHING, parameterized via the _active_search_*
        attributes (see _setup_initial_search_profile()/
        _enter_search_while_approaching())."""
        depth = self._active_search_first_limit + leg_index * self._active_search_step
        return min(depth, self._active_search_max_depth)

    def _is_last_leg(self, leg_index: int) -> bool:
        return self._leg_target_depth(leg_index) >= self._active_search_max_depth - 1.0e-9

    def _start_descend_leg(self, now_s: float) -> None:
        self._phase = self._active_search_phase
        self._active_leg_kind = 'descend'
        self._leg_entry_z = self._ekf_pos[2]
        # Previous: legs only went down, no depth-limit clipping
        # self._descend_target_z = self._active_search_start_z - self._leg_target_depth(self._leg_index)
        # _search_dir: +1 down, -1 up (SEARCH_WHILE_APPROACHING 'up' stage).
        # A leg past a depth limit is clipped to it and is the last leg.
        target = (self._active_search_start_z
                  - self._search_dir * self._leg_target_depth(self._leg_index))
        clipped = self._clamp_z(target, bottom_guard=True)
        self._leg_at_limit = abs(clipped - target) > 1.0e-6
        self._descend_target_z = clipped
        self._leg_entry_time = now_s
        self.get_logger().info(
            f"{self._phase.value} leg {self._leg_index} -> "
            f"{self._leg_target_depth(self._leg_index):.2f} m "
            f"{'below' if self._search_dir > 0 else 'above'} start"
            + (f" (clipped by a depth limit to z={clipped:.2f})" if self._leg_at_limit else "")
        )
        self._publish_state()

    def _start_turn_leg(self, now_s: float) -> None:
        self._phase = self._active_turn_phase
        self._active_leg_kind = 'turn'
        self._leg_entry_yaw = self._target_yaw
        self._leg_entry_time = now_s
        self._leg_turned = 0.0  # see _tick_search_turn
        self._leg_turn_last = now_s
        self._probe_active = False
        self._probe_used_leg = False
        self._probe_steps = 0
        self.get_logger().info(
            f"{self._phase.value} leg {self._leg_index} turn "
            f"(no tag yet at {self._leg_target_depth(self._leg_index):.2f} m)"
        )
        self._publish_state()

    def _enter_hold(self) -> None:
        # Which axis was actively moving when the tag was seen -- that's
        # the one _tick_hold() creeps back on if the tag is subsequently
        # lost before the pose is confirmed.
        self._hold_axis = 'z' if self._phase == MissionState.SEARCH_DESCEND else 'yaw'
        self._phase = MissionState.HOLD
        # Confirmed immediately: entry itself now requires tag_debounce_count
        # consecutive detections (see _on_dock_pose()), so the separate
        # post-entry confirmation step is already satisfied by construction.
        self._hold_confirmed = True
        self._hold_creeping = False
        self._hold_reacquiring = False
        # hold the yaw the AUV actually had when it first saw
        # the tag, not the turn setpoint (it lags the setpoint, so the
        # setpoint yaw was already past the tag)
        # factorgraph trigger -> hold the AUV's actual yaw now
        if self._hold_trigger == 'factorgraph' and self._ekf_quat is not None:
            actual_yaw = yaw_from_quaternion(*self._ekf_quat)
            self.get_logger().info(
                f"HOLD: yaw setpoint {math.degrees(self._target_yaw):.1f} -> "
                f"{math.degrees(actual_yaw):.1f} deg (actual yaw)")
            self._target_yaw = actual_yaw
        elif self._hold_yaw_at_first_detection and self._tag_first_yaw is not None:
            self.get_logger().info(
                f"HOLD: yaw setpoint {math.degrees(self._target_yaw):.1f} -> "
                f"{math.degrees(self._tag_first_yaw):.1f} deg (actual yaw at first detection)")
            self._target_yaw = self._tag_first_yaw
        # x/y/z held where the AUV is at the start of HOLD
        # (previously the search start x/y and the search z setpoint)
        if self._ekf_pos is not None:
            self._target_x = float(self._ekf_pos[0])
            self._target_y = float(self._ekf_pos[1])
            self._target_z = float(self._ekf_pos[2])
        self._hold_z_center = self._target_z
        self._hold_yaw_center = self._target_yaw
        self._target_vz = 0.0
        self._target_yaw_rate = 0.0
        # fresh recovery sweep (see hold_recover_wait)
        self._hold_entry_time = self._now_seconds()
        self._hold_recover_active = False
        self._hold_recover_offset = 0.0
        self._hold_recover_dir = 1.0
        self._hold_recover_last = None
        # EKF yaw-drift correction reference: frozen once, the first time
        # HOLD confirms ("the station is fixed"). See
        # _publish_apriltag_absolute_pose().
        if (self._dock_ref_pos is None and self._ekf_pos is not None
                and self._ekf_quat is not None and self._latest_dock_base_pos is not None):
            self._dock_ref_pos, self._dock_ref_quat = frames.compose(
                self._ekf_pos, self._ekf_quat,
                self._latest_dock_base_pos, self._latest_dock_base_quat,
            )
            self.get_logger().info("Froze apriltag absolute-pose reference (dock_ref) at HOLD")
        self.get_logger().info(
            f"Tag detected ({self._tag_streak} consecutive) -> HOLD (confirmed) at "
            f"({self._target_x:.2f}, {self._target_y:.2f}, {self._target_z:.2f}, "
            f"yaw={math.degrees(self._target_yaw):.1f} deg)"
        )
        self._publish_state()
        # HOLD -> approach: automatic in _tick_hold() (auto_start_approach)
        # or manual via _on_start_approach().

    def _on_start_approach(self, _msg: Empty) -> None:
        if self._phase != MissionState.HOLD:
            self.get_logger().warn(
                f"start_approach ignored -- currently {self._phase.value}, not HOLD")
            return
        # Previous: optional PRE_APPROACH_DESCEND first
        # self._enter_dock_approach()
        if self._pre_approach_enabled:
            self._enter_pre_approach_descend(self._now_seconds())
        else:
            self._enter_dock_approach()

    def _enter_dock_approach(self) -> None:
        """Phase 3: approach the station. See _tick_dock_approach()."""
        self._phase = MissionState.DOCK_APPROACH
        self._dock_approach_reached = False
        self._dock_approach_frozen_pos = None
        self._dock_approach_frozen_quat = None
        # fresh docking x/y integral (kept into DOCKING)
        self._dock_xy_int = np.zeros(2)
        self._dock_xy_last_time = None
        self._dock_fixed_child_z = None  # new constant z (hover point)
        # Previous: new z integral each phase; now carried across states
        # self._dock_z_int = 0.0  # new z integral (see dock_z_ki)
        self._dock_z_last_time = None
        # Previous: new pitch integral each phase; now carried across states
        # self._dock_pitch_int = 0.0  # new pitch integral (see dock_pitch_ki)
        self._dock_pitch_last_time = None
        # Previous: new yaw integral each phase; now carried across states
        # self._dock_yaw_int = 0.0  # new yaw integral (see dock_yaw_ki)
        self._dock_yaw_last_time = None
        # z first again, fresh autonomous-docking timer
        self._dock_approach_hold_xy = None
        self._dock_approach_z_done = False
        self._auto_dock_since = None
        self._auto_dock_out_since = None
        # fresh x/y ramp
        self._dock_approach_ramp_xy = None
        self._dock_approach_ramp_last = None
        self._dock_approach_ramp_done = False
        self._dock_xy_ff = None
        self.get_logger().info("-> DOCK_APPROACH")
        self._publish_state()

    def _compute_dock_tracking(
            self, desired_pos: np.ndarray, desired_quat: tuple[float, float, float, float],
            z1_divisor: Optional[float] = None, velocity_divisor: Optional[float] = None,
            z1_z_divisor: Optional[float] = None, velocity_z_divisor: Optional[float] = None,
            test_raw_z1_zero_velocity: bool = False,
            pid_constant_target: bool = False,  #, see _tick_docking()
    ) -> Optional[tuple[np.ndarray, tuple[float, float, float, float], np.ndarray]]:
        """Shared math for DOCK_APPROACH/DOCKING (identical law, only the
        target and base divisors differ): actual = the AUV's dock point
        pose in odom (EKF (+) dock_offset). z1 = (actual - desired) /
        z1_divisor (defaults to dock_z1_divisor -- DOCK_APPROACH's own;
        DOCKING passes docking_z1_divisor instead, its own separate,
        independently-tunable value -- see _tick_docking()). dot_p_d =
        (actual - desired) / velocity_divisor (defaults to
        dock_velocity_divisor, DOCKING passes docking_velocity_divisor),
        independent of z1's scaling. beta = J^-1*(-H1*z1 + dot_p_d);
        z2 = v_body - beta; Z1 = J^-1*z1, J built from the AUV's own
        current attitude. Publishes Z1/z2 and
        desired/actual odometry as a side effect. Returns (auv_pos,
        auv_quat, raw_diff_pos) -- raw_diff_pos is the *unscaled* position
        error, for the caller's own arrival check -- or None if the
        EKF/dock_offset aren't ready yet.

        z1_divisor/velocity_divisor: base divisor for all six axes; None
        (the default, used by DOCK_APPROACH) falls back to
        dock_z1_divisor/dock_velocity_divisor. DOCKING passes
        docking_z1_divisor/docking_velocity_divisor explicitly instead --
        its own separate, independently-tunable divisor, decoupled from
        DOCK_APPROACH's.

        z1_z_divisor/velocity_z_divisor: optional per-axis override for
        just the z component on top of the base divisor above (used by
        DOCK_APPROACH only, for a gentler/stronger z divisor than
        x/y/roll/pitch/yaw get); None (the default, used by DOCKING)
        means z uses the same (base) divisor as every other axis.

        test_raw_z1_zero_velocity: test-only, temporary -- may be removed
        later. When True, ignores every divisor above: z1 = the raw
        (undivided) relative pose itself, dot_p_d = 0 for every axis.
        """
        if (self._ekf_pos is None or self._ekf_quat is None
                or self._ekf_linear_body is None or self._ekf_angular_body is None
                or not self._ensure_dock_offset()):
            return None

        auv_pos, auv_quat = frames.compose(self._ekf_pos, self._ekf_quat, *self._dock_offset)

        # Compose the fixed 180 deg yaw offset onto the dock target's raw
        # orientation (see _DOCK_YAW_CORRECTION) before comparing.
        desired_quat = frames.quat_mul(desired_quat, _DOCK_YAW_CORRECTION)

        raw_diff_pos = np.asarray(auv_pos, dtype=float) - desired_pos
        raw_diff_ang = np.asarray(quaternion_error(desired_quat, auv_quat), dtype=float)
        raw_diff = np.concatenate([raw_diff_pos, raw_diff_ang])

        raw_diff_msg = Float64MultiArray()
        raw_diff_msg.data = [float(v) for v in raw_diff]
        self._raw_diff_pub.publish(raw_diff_msg)

        self._publish_orientation_error_deg(raw_diff_ang)

        # Previous: near-threshold switch to raw (undivided) z1 for full
        # gain on the final approach. Reverted -- always divide by
        # dock_z1_divisor now, regardless of distance.
        # if float(np.linalg.norm(raw_diff_pos)) < self._dock_near_threshold:
        #     z1 = raw_diff
        # else:
        #     z1 = raw_diff / self._dock_z1_divisor
        if test_raw_z1_zero_velocity:
            # Test-only, temporary -- may be removed later: z1 = the raw
            # relative pose itself, no division; dot_p_d = 0 throughout.
            z1 = raw_diff
            dot_p_d = np.zeros(6)
        else:
            base_z1 = self._dock_z1_divisor if z1_divisor is None else z1_divisor
            z1_divisors = np.full(6, base_z1)
            if z1_z_divisor is not None:
                z1_divisors[2] = z1_z_divisor
            z1 = raw_diff / z1_divisors

            base_vel = self._dock_velocity_divisor if velocity_divisor is None else velocity_divisor
            vel_divisors = np.full(6, base_vel)
            if velocity_z_divisor is not None:
                vel_divisors[2] = velocity_z_divisor
            dot_p_d = raw_diff / vel_divisors
        z1_pos, z1_ang = z1[0:3], z1[3:6]
        dot_p_d_pos, dot_p_d_ang = dot_p_d[0:3], dot_p_d[3:6]

        auv_roll, auv_pitch, _auv_yaw = rpy_from_quaternion(*auv_quat)
        r = rotation_matrix_from_quaternion(*auv_quat)
        t_inv = invert_euler_rate_transform(auv_roll, auv_pitch)

        beta_pos = r.T @ (-self._h1_pos * z1_pos + dot_p_d_pos)
        beta_ang = t_inv @ (-self._h1_ang * z1_ang + dot_p_d_ang)

        v_body_pos = np.asarray(self._ekf_linear_body, dtype=float)
        v_body_ang = np.asarray(self._ekf_angular_body, dtype=float)
        z2_pos = v_body_pos - beta_pos
        z2_ang = v_body_ang - beta_ang

        Z1_pos = r.T @ z1_pos
        Z1_ang = t_inv @ z1_ang

        z1_msg = Float64MultiArray()
        z1_msg.data = [float(v) for v in (*Z1_pos, *Z1_ang)]
        self._z1_pub.publish(z1_msg)
        z2_msg = Float64MultiArray()
        z2_msg.data = [float(v) for v in (*z2_pos, *z2_ang)]
        self._z2_pub.publish(z2_msg)

        self._publish_dock_approach_desired_actual(desired_pos, desired_quat, auv_pos, auv_quat)

        # Previous PID path: published the station
        # dock point's own target pose labeled as base_link's, and a
        # velocity with the wrong sign (+raw_diff points away).
        # desired_rpy = rpy_from_quaternion(*desired_quat)
        # desired_vel_body_xy = (r.T @ dot_p_d_pos)[0:2]
        # self._publish_direct_control_setpoint(desired_pos, desired_rpy, desired_vel_body_xy)

        # PID-guidance path -- see
        # _publish_dock_pid_setpoint(). Same per-axis divisors as z1/dot_p_d
        # above (test mode: full step, zero velocity).
        if test_raw_z1_zero_velocity:
            z1_scale = np.ones(6)
            vel_scale = np.zeros(6)
        else:
            z1_scale = 1.0 / z1_divisors
            vel_scale = 1.0 / vel_divisors
        # DOCKING step 2 -- PID pose setpoint = the
        # (frozen) target itself: current - 1*raw_diff = target. PID only;
        # the RBF Z1/z2 above are unchanged. Velocity setpoint unchanged.
        if pid_constant_target:
            z1_scale = np.ones(6)
        self._publish_dock_pid_setpoint(
            auv_pos, auv_quat, desired_pos, desired_quat, z1_scale, vel_scale)

        return auv_pos, auv_quat, raw_diff_pos

    def _enter_search_while_approaching(self, reason: str = '') -> None:
        """Recovery search from where the AUV is now (x/y/z/yaw at entry):
        turn, then legs of search_while_approaching_descend_step with a turn
        each, down to search_while_approaching_max_depth_delta below the
        entry depth ('down'), back to the entry depth ('return'), then up to
        the same distance above it ('up'). Legs past a depth limit are
        clipped and end that stage. Found -> see the param comment.
        Nothing found -> RETURN_HOME.
        """
        self._phase = MissionState.SEARCH_WHILE_APPROACHING
        self._target_x = float(self._ekf_pos[0])
        self._target_y = float(self._ekf_pos[1])
        self._target_z = float(self._ekf_pos[2])
        self._target_yaw = yaw_from_quaternion(*self._ekf_quat)
        self._target_vx = self._target_vy = 0.0
        self._xy_hold_int = np.zeros(2)
        self._xy_hold_last_time = None
        self._swa_entry_z = float(self._ekf_pos[2])
        self._swa_stage = 'down'
        self._search_dir = 1.0
        self._leg_at_limit = False
        self._active_search_start_z = self._swa_entry_z
        self._active_search_first_limit = self._swa_descend_step
        self._active_search_step = self._swa_descend_step
        self._active_search_max_depth = self._swa_max_depth_delta
        self._active_search_phase = MissionState.SEARCH_WHILE_APPROACHING
        self._active_turn_phase = MissionState.SEARCH_WHILE_APPROACHING
        self._active_search_on_exhausted = self._swa_stage_exhausted
        self._leg_index = -1
        self.get_logger().warn(f"{reason} -> SEARCH_WHILE_APPROACHING")
        self._start_turn_leg(self._now_seconds())

    def _swa_stage_exhausted(self) -> None:
        """Last leg of a SEARCH_WHILE_APPROACHING stage done."""
        now_s = self._now_seconds()
        if self._swa_stage == 'down':
            # straight back to the entry depth (no turns), then the 'up' legs
            self._swa_stage = 'return'
            self._active_leg_kind = 'descend'
            self._leg_entry_z = self._target_z
            self._descend_target_z = self._clamp_z(self._swa_entry_z, bottom_guard=True)
            self._leg_entry_time = now_s
            self._leg_at_limit = False
            self.get_logger().info(
                f"SEARCH_WHILE_APPROACHING: nothing found going down -> back to the "
                f"entry depth z={self._descend_target_z:.2f}, then searching up")
            return
        self.get_logger().warn(
            "SEARCH_WHILE_APPROACHING: nothing found going down and up -> RETURN_HOME")
        self._enter_return_home()

    def _swa_start_up(self, now_s: float) -> None:
        """SEARCH_WHILE_APPROACHING back at the entry depth: legs up."""
        self._swa_stage = 'up'
        self._search_dir = -1.0
        self._leg_index = 0
        self._start_descend_leg(now_s)

    # Previous: tag-timeout only, KILL at the cap, down only
    # def _enter_search_while_approaching(self) -> None:
    #     """Triggered from _tick_dock_approach() when the tag hasn't been
    #     seen for dock_approach_tag_lost_timeout seconds. Reuses the exact
    #     SEARCH_DESCEND/SEARCH_TURN staircase logic (_tick_search_descend()/
    #     _tick_search_turn(), via the shared _active_search_* profile),
    #     parameterized with search_while_approaching_descend_step and a
    #     cap (search_while_approaching_max_depth_delta) measured from the
    #     depth this state was entered at -- not the mission's original
    #     search_start_z. Starts with a turn (leg -1: no descend has
    #     happened yet), per spec, then descend/turn/descend/... in
    #     search_while_approaching_descend_step increments. Tag reacquired
    #     at any point -> back to DOCK_APPROACH (see _on_dock_pose()). Cap
    #     reached with nothing found -> KILL.
    #     """
    #     self._phase = MissionState.SEARCH_WHILE_APPROACHING
    #     # search (and hold x/y) from where the AUV is now,
    #     # not the stale HOLD/search targets from before DOCK_APPROACH.
    #     self._target_x = float(self._ekf_pos[0])
    #     self._target_y = float(self._ekf_pos[1])
    #     self._target_z = float(self._ekf_pos[2])
    #     self._target_yaw = yaw_from_quaternion(*self._ekf_quat)
    #     self._target_vx = self._target_vy = 0.0
    #     self._xy_hold_int = np.zeros(2)
    #     self._xy_hold_last_time = None
    #     self._active_search_start_z = self._ekf_pos[2]
    #     self._active_search_first_limit = self._swa_descend_step
    #     self._active_search_step = self._swa_descend_step
    #     self._active_search_max_depth = self._swa_max_depth_delta
    #     self._active_search_phase = MissionState.SEARCH_WHILE_APPROACHING
    #     self._active_turn_phase = MissionState.SEARCH_WHILE_APPROACHING
    #     self._active_search_on_exhausted = lambda: self._enter_kill(
    #         f"search_while_approaching: reached {self._swa_max_depth_delta:.2f} m "
    #         f"recovery cap without a tag detection"
    #     )
    #     self._leg_index = -1
    #     self.get_logger().warn(
    #         f"DOCK_APPROACH: tag lost for >= {self._dock_approach_tag_lost_timeout:.0f}s "
    #         f"-> SEARCH_WHILE_APPROACHING"
    #     )
    #     self._start_turn_leg(self._now_seconds())

    def _fg_station_lost(self) -> bool:
        """factorgraph mode: the factor graph has lost the station (left
        TRACKING, i.e. NO_STATION after a backend reset)."""
        return (self._dock_pose_source == 'factorgraph' and self._fg_state is not None
                and self._fg_state != DockState.TRACKING)

    def _tick_dock_approach(self, now_s: float) -> None:
        # Previous: tag timeout in both modes
        # if (self._last_tag_time is not None
        #         and (now_s - self._last_tag_time) >= self._dock_approach_tag_lost_timeout):
        #     self._enter_search_while_approaching()
        #     return
        # factorgraph: the station pose stays known while TRACKING, so no
        # tag timeout -- only losing the station starts the recovery search.
        if self._fg_station_lost():
            self._enter_search_while_approaching(
                "DOCK_APPROACH: factor graph lost the station")
            return
        if (self._dock_pose_source == 'apriltag' and self._last_tag_time is not None
                and (now_s - self._last_tag_time) >= self._dock_approach_tag_lost_timeout):
            self._enter_search_while_approaching(
                f"DOCK_APPROACH: tag lost for >= {self._dock_approach_tag_lost_timeout:.0f} s")
            return
        if self._dock_approach_reached:
            # Previous: frozen target is stored in the source's
            # own frame now (see _freeze_target()/_thaw_target())
            # desired_pos = np.asarray(self._dock_approach_frozen_pos, dtype=float)
            # desired_quat = self._dock_approach_frozen_quat
            thawed = self._thaw_target(
                self._dock_approach_frozen_pos, self._dock_approach_frozen_quat)
            if thawed is None:
                return
            desired_pos, desired_quat = thawed
        else:
            # Recorded pose (see _publish_dock_point_odom()) -- last fresh
            # detection composed with the EKF pose *at that instant*, held
            # as-is until the next detection updates it. Deliberately NOT
            # recomputed here from the live/current EKF pose, which would
            # let the AUV's current attitude leak into the target once the
            # tag is lost (the previous bug).
            # Previous: replaced by _dock_target_odom()
            # (dock_pose_source: apriltag = this same recorded pose, or factorgraph)
            # if self._dock_point_odom_pos is None:
            #     return
            # dock_pos, dock_quat = self._dock_point_odom_pos, self._dock_point_odom_quat
            target = self._dock_target_odom()
            if target is None:
                return
            dock_pos, dock_quat = target
            desired_pos = np.array(
                [dock_pos[0], dock_pos[1], dock_pos[2] + self._dock_approach_hover_offset_z])
            desired_quat = dock_quat
            # z first (dock_approach_z_first) -- until the AUV
            # dock point is within dock_approach_z_first_tol of the hover
            # height, x/y are held where it was when DOCK_APPROACH started.
            if self._dock_approach_z_first and not self._dock_approach_z_done:
                if self._ekf_pos is None or not self._ensure_dock_offset():
                    return
                auv_dp, _q = frames.compose(self._ekf_pos, self._ekf_quat, *self._dock_offset)
                if self._dock_approach_hold_xy is None:
                    self._dock_approach_hold_xy = (float(auv_dp[0]), float(auv_dp[1]))
                    self.get_logger().info(
                        f"DOCK_APPROACH: z first -- holding x/y at "
                        f"({auv_dp[0]:.2f}, {auv_dp[1]:.2f}), going to hover z {desired_pos[2]:.2f}")
                # Previous: symmetric tolerance, replaced below
                # if abs(float(auv_dp[2]) - float(desired_pos[2])) <= self._dock_approach_z_first_tol:
                # dz > 0 = above the hover height (z up)
                dz = float(auv_dp[2]) - float(desired_pos[2])
                if -self._dock_approach_z_first_tol <= dz <= self._dock_approach_z_first_tol_above:
                    self._dock_approach_z_done = True
                    self.get_logger().info("DOCK_APPROACH: hover z reached -> moving x/y to the hover point")
                else:
                    desired_pos = np.array([self._dock_approach_hold_xy[0],
                                            self._dock_approach_hold_xy[1], desired_pos[2]])
            # x/y ramp (dock_approach_xy_ramp_speed) -- once z
            # is done, the x/y target slides from the held x/y (or where the
            # AUV dock point is) to the hover point at a fixed speed instead of
            # jumping there; the ramp speed is also fed forward as a desired
            # x/y velocity (see _publish_dock_pid_setpoint()).
            self._dock_xy_ff = None
            if (self._dock_approach_xy_ramp_speed > 0.0 and not self._dock_approach_ramp_done
                    and ((not self._dock_approach_z_first) or self._dock_approach_z_done)):
                hover_xy = np.array([desired_pos[0], desired_pos[1]], dtype=float)
                if self._dock_approach_ramp_xy is None:
                    if self._dock_approach_hold_xy is not None:
                        start = np.array(self._dock_approach_hold_xy, dtype=float)
                    elif self._ekf_pos is not None and self._ensure_dock_offset():
                        _p, _q = frames.compose(self._ekf_pos, self._ekf_quat, *self._dock_offset)
                        start = np.array([_p[0], _p[1]], dtype=float)
                    else:
                        return
                    self._dock_approach_ramp_xy = start
                    self._dock_approach_ramp_last = now_s
                    self.get_logger().info(
                        f"DOCK_APPROACH: x/y ramp to the hover point at "
                        f"{self._dock_approach_xy_ramp_speed:.3f} m/s "
                        f"({float(np.linalg.norm(hover_xy - start)):.2f} m)")
                dt_r = min(max(now_s - self._dock_approach_ramp_last, 0.0), 0.5)
                self._dock_approach_ramp_last = now_s
                to_go = hover_xy - self._dock_approach_ramp_xy
                dist_r = float(np.linalg.norm(to_go))
                step = self._dock_approach_xy_ramp_speed * dt_r
                if dist_r <= step:
                    self._dock_approach_ramp_done = True
                    self.get_logger().info("DOCK_APPROACH: x/y ramp done -> target = hover point")
                else:
                    direction = to_go / dist_r
                    self._dock_approach_ramp_xy = self._dock_approach_ramp_xy + direction * step
                    self._dock_xy_ff = direction * self._dock_approach_xy_ramp_speed
                    desired_pos = np.array([self._dock_approach_ramp_xy[0],
                                            self._dock_approach_ramp_xy[1], desired_pos[2]])

        result = self._compute_dock_tracking(
            desired_pos, desired_quat,
            z1_z_divisor=self._dock_approach_z1_z_divisor,
            velocity_z_divisor=self._dock_approach_velocity_z_divisor,
            test_raw_z1_zero_velocity=self._dock_approach_test_raw_z1_zero_velocity,
        )
        if result is None:
            return
        # Previous: auv_quat is used now (autonomous docking check)
        # _auv_pos, _auv_quat, raw_diff_pos = result
        _auv_pos, auv_quat, raw_diff_pos = result
        # while z first is still running, desired_pos is the
        # held x/y, not the hover point -- no "reached" / auto docking yet.
        # Previous: also wait for the x/y ramp now
        # xy_on_hover = (not self._dock_approach_z_first) or self._dock_approach_z_done
        xy_on_hover = (((not self._dock_approach_z_first) or self._dock_approach_z_done)
                       and (self._dock_approach_xy_ramp_speed <= 0.0
                            or self._dock_approach_ramp_done))

        dist = float(np.linalg.norm(raw_diff_pos))
        # Previous: see xy_on_hover
        # if dist < self._dock_approach_pos_tol and not self._dock_approach_reached:
        if (dist < self._dock_approach_pos_tol and not self._dock_approach_reached
                and xy_on_hover):
            self._dock_approach_reached = True
            # Previous: see _freeze_target()
            # self._dock_approach_frozen_pos = tuple(desired_pos)
            # self._dock_approach_frozen_quat = desired_quat
            self._dock_approach_frozen_pos, self._dock_approach_frozen_quat = \
                self._freeze_target(desired_pos, desired_quat)
            self.get_logger().info("DOCK_APPROACH: hover point reached, staying there")

        # autonomous DOCK_APPROACH -> DOCKING (auto_start_docking)
        # -- x/y (each, AUV dock-point axes), z and yaw inside their
        # tolerances of the hover point continuously for auto_docking_hold_time.
        if self._auto_start_docking and xy_on_hover:
            e_body = rotation_matrix_from_quaternion(*auv_quat).T @ raw_diff_pos
            q_d = frames.quat_mul(desired_quat, _DOCK_YAW_CORRECTION)
            yaw_err = wrap_to_pi(yaw_from_quaternion(*auv_quat) - yaw_from_quaternion(*q_d))
            # Previous: x/y/z/yaw only
            # inside = (abs(e_body[0]) <= self._auto_docking_xy_tol
            #           and abs(e_body[1]) <= self._auto_docking_xy_tol
            #           and abs(e_body[2]) <= self._auto_docking_z_tol
            #           and abs(yaw_err) <= self._auto_docking_yaw_tol)
            rp_err = self._roll_pitch_error(auv_quat, q_d)
            inside = (abs(e_body[0]) <= self._auto_docking_xy_tol
                      and abs(e_body[1]) <= self._auto_docking_xy_tol
                      and abs(e_body[2]) <= self._auto_docking_z_tol
                      and abs(yaw_err) <= self._auto_docking_yaw_tol
                      and max(abs(rp_err[0]), abs(rp_err[1])) <= self._auto_docking_rp_tol)
            # Previous: one tick outside reset the timer (gtsam's
            # few-cm z jitter kept resetting it) -- replaced by the grace time below
            # if not inside:
            #     if self._auto_dock_since is not None:
            #         self.get_logger().info(
            #             f"auto docking: left the tolerance (x={e_body[0]:+.3f}, "
            #             f"y={e_body[1]:+.3f}, z={e_body[2]:+.3f} m, "
            #             f"yaw={math.degrees(yaw_err):+.1f} deg) -- timer reset")
            #     self._auto_dock_since = None
            # the timer only resets after auto_docking_grace_time
            # continuously outside the tolerance.
            if not inside:
                if self._auto_dock_since is not None:
                    if self._auto_dock_out_since is None:
                        self._auto_dock_out_since = now_s
                    elif now_s - self._auto_dock_out_since > self._auto_docking_grace_time:
                        self.get_logger().info(
                            f"auto docking: outside the tolerance for more than "
                            f"{self._auto_docking_grace_time:.1f} s (x={e_body[0]:+.3f}, "
                            f"y={e_body[1]:+.3f}, z={e_body[2]:+.3f} m, "
                            f"yaw={math.degrees(yaw_err):+.1f} deg) -- timer reset")
                        self._auto_dock_since = None
                        self._auto_dock_out_since = None
                return
            self._auto_dock_out_since = None  # back inside
            if self._auto_dock_since is None:
                self._auto_dock_since = now_s
                self.get_logger().info(
                    f"auto docking: inside the tolerance, DOCKING in "
                    f"{self._auto_docking_hold_time:.0f} s if it stays there")
            elif now_s - self._auto_dock_since >= self._auto_docking_hold_time:
                self.get_logger().info(
                    f"auto docking: {self._auto_docking_hold_time:.0f} s inside the tolerance "
                    f"(x={e_body[0]:+.3f}, y={e_body[1]:+.3f}, z={e_body[2]:+.3f} m, "
                    f"yaw={math.degrees(yaw_err):+.1f} deg) -> DOCKING")
                self._enter_docking()
                return

    def _on_start_docking(self, _msg: Empty) -> None:
        if self._phase != MissionState.DOCK_APPROACH:
            self.get_logger().warn(
                f"start_docking ignored -- currently {self._phase.value}, not DOCK_APPROACH")
            return
        self._enter_docking()

    def _on_abort_docking(self, _msg: Empty) -> None:
        if self._phase != MissionState.DOCKING:
            self.get_logger().warn(
                f"abort_docking ignored -- currently {self._phase.value}, not DOCKING")
            return
        self.get_logger().info("abort_docking -> DOCK_APPROACH")
        self._enter_dock_approach()

    def _enter_docking(self) -> None:
        """Phase 3, automatic (auto_start_docking) or _on_start_docking(). Same
        law as DOCK_APPROACH, just targeting the dock point itself
        (z offset 0) instead of the hover point.
        """
        self._phase = MissionState.DOCKING
        self._docking_reached = False
        self._docking_frozen_pos = None
        self._docking_frozen_quat = None
        # start in step 1
        self._docked_since = None
        self._docked_out_since = None
        self._docking_near = False
        self._docking_near_pos = None
        self._docking_near_quat = None
        self._dock_fixed_child_z = None  # new constant z (dock point)
        # Previous: new z integral each phase; now carried across states
        # self._dock_z_int = 0.0  # new z integral (see dock_z_ki)
        self._dock_z_last_time = None
        # Previous: new pitch integral each phase; now carried across states
        # self._dock_pitch_int = 0.0  # new pitch integral (see dock_pitch_ki)
        self._dock_pitch_last_time = None
        # Previous: new yaw integral each phase; now carried across states
        # self._dock_yaw_int = 0.0  # new yaw integral (see dock_yaw_ki)
        self._dock_yaw_last_time = None
        self._docking_pressing = False  # line up first (docking_press_xy_tol)
        self._reset_unstick()  # no stuck recovery yet
        self.get_logger().info("DOCK_APPROACH -> DOCKING")
        self._publish_state()

    def _tick_docking(self, now_s: float) -> None:
        # Previous: frozen targets are stored in the source's own
        # frame now, and the live target comes from _dock_target_odom()
        # (dock_pose_source) -- see _freeze_target()/_thaw_target()
        # if self._docking_reached:
        #     desired_pos = np.asarray(self._docking_frozen_pos, dtype=float)
        #     desired_quat = self._docking_frozen_quat
        # # step 2 -- constant (frozen) dock point
        # elif self._docking_near:
        #     desired_pos = np.asarray(self._docking_near_pos, dtype=float)
        #     desired_quat = self._docking_near_quat
        # else:
        #     # Recorded pose, same as _tick_dock_approach() -- see
        #     # _publish_dock_point_odom().
        #     if self._dock_point_odom_pos is None:
        #         return
        #     desired_pos = np.array(self._dock_point_odom_pos, dtype=float)  # z offset 0
        #     desired_quat = self._dock_point_odom_quat
        # factor graph lost the station during DOCKING -> recovery search
        if self._phase == MissionState.DOCKING and self._fg_station_lost():
            self._enter_search_while_approaching("DOCKING: factor graph lost the station")
            return
        # Previous: no stuck recovery
        # if self._docking_reached:
        if self._unstick_stage is not None:
            # stuck recovery uses the live estimate (re-frozen after it)
            target = self._dock_target_odom()
        elif self._docking_reached:
            target = self._thaw_target(self._docking_frozen_pos, self._docking_frozen_quat)
        elif self._docking_near:  # step 2 -- constant (frozen) dock point
            target = self._thaw_target(self._docking_near_pos, self._docking_near_quat)
        else:
            target = self._dock_target_odom()
        if target is None:
            return
        desired_pos = np.asarray(target[0], dtype=float)  # z offset 0
        desired_quat = target[1]
        # stuck recovery moves the x/y target (z: see _unstick_z_shift)
        dock_pos = desired_pos
        if self._unstick_stage is not None:
            desired_pos = self._unstick_xy_target(dock_pos)

        # Previous: replaced by the call below (adds pid_constant_target)
        # result = self._compute_dock_tracking(
        #     desired_pos, desired_quat,
        #     z1_divisor=self._docking_z1_divisor,
        #     velocity_divisor=self._docking_velocity_divisor,
        # )
        # in step 2 the PID pose setpoint is the dock point
        # itself (undivided), not current - raw_diff/divisor.
        result = self._compute_dock_tracking(
            desired_pos, desired_quat,
            z1_divisor=self._docking_z1_divisor,
            velocity_divisor=self._docking_velocity_divisor,
            pid_constant_target=(self._docking_near or self._docking_reached),
        )
        if result is None:
            return
        # Previous: _auv_quat is used now (step 2 check below)
        # _auv_pos, _auv_quat, raw_diff_pos = result
        _auv_pos, auv_quat, raw_diff_pos = result

        # stuck detection / recovery (see docking_stuck_time); the step 2,
        # reached and DOCKED checks wait until the recovery is over
        if self._phase == MissionState.DOCKING:
            q_dock = frames.quat_mul(desired_quat, _DOCK_YAW_CORRECTION)
            if (self._unstick_stage is not None
                    or self._check_docking_stuck(now_s, _auv_pos, auv_quat, dock_pos, q_dock)):
                self._tick_unstick(now_s, _auv_pos, auv_quat, dock_pos, q_dock)
                return

        # step 1 -> step 2 when x and y (AUV dock-point
        # axes, i.e. what tag_relative_pose shows) are each within
        # docking_near_tol; z is ignored -- step 2 is what closes z.
        if not self._docking_near:
            e_body = rotation_matrix_from_quaternion(*auv_quat).T @ raw_diff_pos
            if (abs(e_body[0]) <= self._docking_near_tol
                    and abs(e_body[1]) <= self._docking_near_tol):
                self._docking_near = True
                # Previous: see _freeze_target()
                # self._docking_near_pos = tuple(float(v) for v in desired_pos)
                # self._docking_near_quat = desired_quat
                self._docking_near_pos, self._docking_near_quat = \
                    self._freeze_target(desired_pos, desired_quat)
                self.get_logger().info(
                    f"DOCKING step 2: x/y within {self._docking_near_tol:.2f} m "
                    f"(x={e_body[0]:+.3f}, y={e_body[1]:+.3f}, z={e_body[2]:+.3f}) "
                    f"-> constant dock point setpoint")

        dist = float(np.linalg.norm(raw_diff_pos))
        if dist < self._dock_approach_pos_tol and not self._docking_reached:
            self._docking_reached = True
            # Previous: see _freeze_target()
            # self._docking_frozen_pos = tuple(desired_pos)
            # self._docking_frozen_quat = desired_quat
            self._docking_frozen_pos, self._docking_frozen_quat = \
                self._freeze_target(desired_pos, desired_quat)
            self.get_logger().info("DOCKING: dock point reached, staying there")

        # docking accomplished -- x, y, z each within
        # docked_pos_tol and yaw within docked_yaw_tol_deg (AUV dock-point
        # axes), continuously for docked_hold_time -> DOCKED. DOCKED keeps
        # running this same tick, i.e. keeps holding at the dock.
        if self._phase == MissionState.DOCKING and self._docking_near:
            e_body = rotation_matrix_from_quaternion(*auv_quat).T @ raw_diff_pos
            q_d = frames.quat_mul(desired_quat, _DOCK_YAW_CORRECTION)
            yaw_err = wrap_to_pi(yaw_from_quaternion(*auv_quat) - yaw_from_quaternion(*q_d))
            # Previous: separate z tolerance + grace time below
            # inside = (bool(np.all(np.abs(e_body) <= self._docked_pos_tol))
            #           and abs(yaw_err) <= self._docked_yaw_tol)
            # if not inside:
            #     self._docked_since = None
            # elif self._docked_since is None:
            #     self._docked_since = now_s
            # elif now_s - self._docked_since >= self._docked_hold_time:
            #     self._enter_docked(e_body, yaw_err)
            # z checked against docked_z_tol (<= 0: docked_pos_tol);
            # the hold timer only restarts after docked_grace_time s
            # continuously outside (single-tick jumps don't count).
            z_tol = self._docked_z_tol if self._docked_z_tol > 0.0 else self._docked_pos_tol
            # Previous: x/y/z/yaw only
            # inside = (abs(e_body[0]) <= self._docked_pos_tol
            #           and abs(e_body[1]) <= self._docked_pos_tol
            #           and abs(e_body[2]) <= z_tol
            #           and abs(yaw_err) <= self._docked_yaw_tol)
            rp_err = self._roll_pitch_error(auv_quat, q_d)
            inside = (abs(e_body[0]) <= self._docked_pos_tol
                      and abs(e_body[1]) <= self._docked_pos_tol
                      and abs(e_body[2]) <= z_tol
                      and abs(yaw_err) <= self._docked_yaw_tol
                      and max(abs(rp_err[0]), abs(rp_err[1])) <= self._docked_rp_tol)
            if not inside:
                if self._docked_out_since is None:
                    self._docked_out_since = now_s
                if now_s - self._docked_out_since > self._docked_grace_time:
                    self._docked_since = None
            else:
                self._docked_out_since = None
                if self._docked_since is None:
                    self._docked_since = now_s
                elif now_s - self._docked_since >= self._docked_hold_time:
                    self._enter_docked(e_body, yaw_err, rp_err)

    # ---- stuck in DOCKING: detection and recovery (docking_stuck_time) ----
    def _reset_unstick(self) -> None:
        self._unstick_stage: Optional[str] = None   # back, fwd, descend, settle, center
        self._unstick_z_shift: Optional[float] = None  # z target above the dock point (m)
        self._stuck_z_ref = None          # (time, |z error|) of the last progress
        self._stuck_tilt_since: Optional[float] = None
        self._unstick_cycles = 0
        self._unstick_anchor = None       # x/y (odom) where the AUV got stuck
        self._unstick_heading = None      # unit x/y heading (odom) at that time
        self._unstick_z_err0 = 0.0        # |z error| when it got stuck
        self._unstick_hold_xy = None      # x/y held while descending
        self._unstick_leg_start: Optional[float] = None
        self._unstick_stage_start: Optional[float] = None
        self._unstick_last_time: Optional[float] = None

    def _docking_normal_z_shift(self) -> float:
        """z target of DOCKING above the dock point without recovery (line-up
        height, or -press once lined up), same as _publish_dock_pid_setpoint()."""
        if self._docking_z_extra_depth <= 0.0 and self._docking_lineup_height <= 0.0:
            return 0.0
        return (-self._docking_z_extra_depth if self._docking_pressing
                else self._docking_lineup_height)

    def _unstick_xy_target(self, dock_pos: np.ndarray) -> np.ndarray:
        """Recovery x/y target (z stays the dock point's): back/forward along
        the heading around where it got stuck, held while descending, the
        dock point when re-centering."""
        p = np.asarray(dock_pos, dtype=float).copy()
        if self._unstick_stage in ('back', 'fwd'):
            sign = -1.0 if self._unstick_stage == 'back' else 1.0
            p[0:2] = self._unstick_anchor + sign * self._unstick_dist * self._unstick_heading
        elif self._unstick_stage in ('descend', 'settle'):
            p[0:2] = self._unstick_hold_xy
        return p

    def _check_docking_stuck(self, now_s, auv_pos, auv_quat, dock_pos, q_dock) -> bool:
        """True (and recovery started) when, for docking_stuck_time s, the z
        error stays above docking_stuck_z_err without shrinking by
        docking_stuck_progress, or roll/pitch error stays above
        docking_stuck_tilt_deg."""
        if self._stuck_time <= 0.0 or self._ekf_quat is None:
            return False
        z_err = abs(float(auv_pos[2] - dock_pos[2]) - self._docking_normal_z_shift())
        rp = self._roll_pitch_error(auv_quat, q_dock)
        tilt = max(abs(rp[0]), abs(rp[1]))
        if z_err <= self._stuck_z_err:
            self._stuck_z_ref = None
        elif self._stuck_z_ref is None or z_err < self._stuck_z_ref[1] - self._stuck_progress:
            self._stuck_z_ref = (now_s, z_err)  # still getting closer
        z_stuck = self._stuck_z_ref is not None and now_s - self._stuck_z_ref[0] >= self._stuck_time
        if tilt <= self._stuck_tilt:
            self._stuck_tilt_since = None
        elif self._stuck_tilt_since is None:
            self._stuck_tilt_since = now_s
        tilt_stuck = (self._stuck_tilt_since is not None
                      and now_s - self._stuck_tilt_since >= self._stuck_time)
        if not (z_stuck or tilt_stuck):
            return False
        yaw = yaw_from_quaternion(*self._ekf_quat)  # AUV heading (base_link x)
        self._unstick_stage = 'back'
        self._unstick_anchor = np.asarray(auv_pos[0:2], dtype=float).copy()
        self._unstick_heading = np.array([math.cos(yaw), math.sin(yaw)])
        self._unstick_z_err0 = z_err
        self._unstick_cycles = 0
        self._unstick_leg_start = now_s
        self._stuck_z_ref = None
        self._stuck_tilt_since = None
        self.get_logger().warn(
            f"DOCKING: stuck for {self._stuck_time:.0f} s (z error {z_err:.3f} m, "
            f"roll {math.degrees(rp[0]):+.1f}, pitch {math.degrees(rp[1]):+.1f} deg) -> "
            f"moving back/forward {self._unstick_dist:.2f} m to get free")
        return True

    def _tick_unstick(self, now_s, auv_pos, auv_quat, dock_pos, q_dock) -> None:
        dt = (0.0 if self._unstick_last_time is None
              else min(max(now_s - self._unstick_last_time, 0.0), 0.5))
        self._unstick_last_time = now_s
        height = float(auv_pos[2] - dock_pos[2])  # dock point above the station's
        stage = self._unstick_stage
        if stage in ('back', 'fwd'):
            z_err = abs(height - self._docking_normal_z_shift())
            rp = self._roll_pitch_error(auv_quat, q_dock)
            if (z_err <= self._unstick_z_err0 - self._unstick_free_drop
                    and max(abs(rp[0]), abs(rp[1])) <= self._stuck_tilt):
                self._unstick_stage = 'descend'
                self._unstick_hold_xy = np.asarray(auv_pos[0:2], dtype=float).copy()
                self._unstick_z_shift = height  # hold here, then go down slowly
                self._unstick_stage_start = now_s
                self.get_logger().info(
                    f"DOCKING: free (z error {z_err:.3f} m) -> descending "
                    f"{self._unstick_descent_speed:.2f} m/s until a tag is seen")
                return
            target = self._unstick_xy_target(dock_pos)[0:2]
            reached = float(np.linalg.norm(np.asarray(auv_pos[0:2]) - target)) <= self._unstick_tol
            if reached or now_s - self._unstick_leg_start >= self._unstick_leg_timeout:
                if stage == 'back':
                    self._unstick_stage = 'fwd'
                else:
                    self._unstick_cycles += 1
                    if self._unstick_cycles >= self._unstick_cycles_max:
                        self.get_logger().warn(
                            f"DOCKING: still stuck after {self._unstick_cycles} back/forward "
                            f"cycles -> RETURN_HOME")
                        self._reset_unstick()
                        self._enter_return_home()
                        return
                    self._unstick_stage = 'back'
                self._unstick_leg_start = now_s
                self.get_logger().info(
                    f"DOCKING: still stuck (z error {z_err:.3f} m) -> moving "
                    f"{'back' if self._unstick_stage == 'back' else 'forward'} "
                    f"(cycle {self._unstick_cycles + 1}/{self._unstick_cycles_max})")
            return
        if stage == 'descend':
            if self._last_tag_time is not None and self._last_tag_time >= self._unstick_stage_start:
                self._unstick_stage = 'settle'
                self._unstick_stage_start = now_s
                self.get_logger().info(
                    f"DOCKING: tag seen {height:.3f} m above the dock point -> holding "
                    f"{self._unstick_settle:.0f} s, then re-centering")
                return
            floor = max(self._docking_lineup_height, 0.0)
            self._unstick_z_shift = max(floor, self._unstick_z_shift - self._unstick_descent_speed * dt)
            if self._unstick_z_shift <= floor:
                self._unstick_stage = 'center'
                self.get_logger().info(
                    "DOCKING: no tag seen down to the line-up height -> re-centering")
            return
        if stage == 'settle':
            if now_s - self._unstick_stage_start >= self._unstick_settle:
                self._unstick_stage = 'center'
                self.get_logger().info("DOCKING: re-centering x/y on the dock point")
            return
        # center: x/y to the dock point at the held z
        e_d = rotation_matrix_from_quaternion(*auv_quat).T @ (
            np.asarray(auv_pos, dtype=float) - np.asarray(dock_pos, dtype=float))
        if (self._docking_press_xy_tol <= 0.0
                or bool(np.all(np.abs(e_d[0:2]) <= self._docking_press_xy_tol))):
            self.get_logger().info(
                f"DOCKING: re-centered (x={e_d[0]:+.3f}, y={e_d[1]:+.3f}) -> continuing docking")
            self._reset_unstick()
            # start DOCKING over from the live estimate (step 1, line-up)
            self._docking_near = False
            self._docking_reached = False
            self._docking_pressing = False
            self._docked_since = None
            self._docked_out_since = None

    def _enter_docked(self, e_body: np.ndarray, yaw_err: float,
                      rp_err: tuple[float, float] = (0.0, 0.0)) -> None:
        self._phase = MissionState.DOCKED
        self._docking_accomplished = True  # stops docking_timeout
        self.get_logger().info(
            f"DOCKING ACCOMPLISHED: x={e_body[0]:+.3f} y={e_body[1]:+.3f} "
            f"z={e_body[2]:+.3f} m, roll={math.degrees(rp_err[0]):+.1f} "
            f"pitch={math.degrees(rp_err[1]):+.1f} yaw={math.degrees(yaw_err):+.1f} deg "
            f"for {self._docked_hold_time:.0f} s -> DOCKED (holding at the dock)")
        msg = Bool()
        msg.data = True
        self._docking_accomplished_pub.publish(msg)
        self._publish_state()

    def _roll_pitch_error(self, quat, quat_target) -> tuple[float, float]:
        """(roll, pitch) of quat minus quat_target, wrapped (rad)."""
        r, p, _y = rpy_from_quaternion(*quat)
        rt, pt, _yt = rpy_from_quaternion(*quat_target)
        return wrap_to_pi(r - rt), wrap_to_pi(p - pt)

    def _publish_returned_home(self, value: bool) -> None:
        msg = Bool()
        msg.data = value
        self._returned_home_pub.publish(msg)

    def _publish_orientation_error_deg(self, raw_diff_ang: np.ndarray) -> None:
        """Monitoring only: raw_diff_ang (actual - desired, straight from
        quaternion_error(), in radians) republished as [roll, pitch, yaw]
        in degrees -- before Z1's R^T/T_theta^-1 rotation and (in
        _compute_dock_tracking()) before any dock_z1_divisor scaling.
        """
        msg = Float64MultiArray()
        msg.data = [math.degrees(float(v)) for v in raw_diff_ang]
        self._orientation_error_deg_pub.publish(msg)

    # PID-guidance test path (see __init__'s
    # _direct_control_pub/_change_state_client setup). Called from both
    # _compute_and_publish_tracking_() (search/HOLD) and
    # _compute_dock_tracking() (DOCK_APPROACH/DOCKING) -- after those
    # functions' own Z1/z2/raw_diff publishes, and wrapped defensively,
    # so a problem here can never prevent docking_control_node's own
    # inputs from going out.
    def _maybe_request_helm_docking_state(self) -> None:
        """Fire-and-forget, non-blocking: ask mvp_helm to switch into its
        "docking" FSM state (see helm_sim.yaml) so bhv_direct_control
        actually has priority and starts forwarding our setpoints to
        mvp_control. Only ever attempted once per node lifetime, and
        only once the service is actually available -- silently retries
        (no log spam) on ticks before mvp_helm has come up, and stays
        silent forever if mvp_helm/mvp_control aren't running at all
        (e.g. while testing docking_control_node instead).
        """
        if self._helm_docking_state_requested:
            return
        if not self._request_helm_state('docking'):
            return
        self._helm_docking_state_requested = True

    # Previous: replaced by the version below, which can chain a
    # second state (needed because helm 'kill' only transitions to 'start',
    # so resuming must go kill -> start -> docking).
    # def _request_helm_state(self, state_name: str) -> bool:
    #     """Fire-and-forget, non-blocking mvp_helm change_state request.
    #     Returns False (does nothing else) if the service isn't currently
    #     available -- never blocks waiting for it. Safe to call with
    #     mvp_helm/mvp_control not running at all (e.g. while testing
    #     docking_control_node instead) -- just returns False every time.
    #     """
    #     if not self._change_state_client.service_is_ready():
    #         return False
    #     req = ChangeState.Request()
    #     req.state = state_name
    #     req.caller = self.get_name()
    #     future = self._change_state_client.call_async(req)
    #     future.add_done_callback(
    #         lambda f: self._on_change_state_response(f, state_name))
    #     return True

    # same as above, plus optional next_state requested
    # once this one is accepted.
    def _request_helm_state(self, state_name: str, next_state: Optional[str] = None) -> bool:
        """Fire-and-forget, non-blocking mvp_helm change_state request.
        Returns False (does nothing else) if the service isn't currently
        available -- never blocks waiting for it. Safe to call with
        mvp_helm/mvp_control not running at all (e.g. while testing
        docking_control_node instead) -- just returns False every time.
        If next_state is given, it is requested once state_name is accepted.
        """
        if not self._change_state_client.service_is_ready():
            return False
        req = ChangeState.Request()
        req.state = state_name
        req.caller = self.get_name()
        future = self._change_state_client.call_async(req)
        future.add_done_callback(
            lambda f: self._on_change_state_response(f, state_name, next_state))
        return True

    # enable/disable mvp_control (fire-and-forget, same
    # pattern as _request_helm_state()). Returns False if the service
    # isn't available (e.g. testing docking_control_node instead).
    def _request_controller_enabled(self, enabled: bool) -> bool:
        if not self._controller_set_client.service_is_ready():
            return False
        req = SetBool.Request()
        req.data = enabled
        future = self._controller_set_client.call_async(req)
        future.add_done_callback(
            lambda f: self._on_controller_set_response(f, enabled))
        return True

    def _on_controller_set_response(self, future, enabled: bool) -> None:
        try:
            resp = future.result()
        except Exception as exc:  # noqa: BLE001 -- never let this affect the mission
            self.get_logger().warn(f"controller/set({enabled}) call failed: {exc}")
            return
        self.get_logger().info(f"mvp_control: {resp.message}")

    # Previous: replaced by the version below (adds next_state)
    # def _on_change_state_response(self, future, state_name: str) -> None:
    def _on_change_state_response(self, future, state_name: str,
                                  next_state: Optional[str] = None) -> None:
        try:
            resp = future.result()
        except Exception as exc:  # noqa: BLE001 -- never let this affect the mission
            self.get_logger().warn(f"mvp_helm change_state({state_name}) call failed: {exc}")
            return
        if resp.status:
            self.get_logger().info(f"mvp_helm switched to '{state_name}' state")
            # chain the next state (e.g. start -> docking)
            if next_state is not None:
                self._request_helm_state(next_state)
        else:
            self.get_logger().warn(f"mvp_helm rejected change_state to '{state_name}'")

    def _publish_dock_pid_setpoint(
            self, auv_pos: np.ndarray, auv_quat: tuple[float, float, float, float],
            desired_pos: np.ndarray, desired_quat: tuple[float, float, float, float],
            z1_scale: np.ndarray, vel_scale: np.ndarray,
    ) -> None:
        """PID-guidance setpoint for DOCK_APPROACH/DOCKING.

        Step 1 -- dock point, odom frame. Target = the dock-point target
        itself, held fixed until it moves more than pid_target_pos_tol /
        pid_target_ang_tol_deg (mvp_control resets the integral on every
        setpoint change). Desired velocity is -raw_diff*vel_scale (same
        divisors as the RBF dot_p_d). (Update: z1_scale drives the
        carrot again, desired = current - z1_scale*raw_diff, since mvp_control
        no longer zeroes the integral on setpoint change; hold tolerances are
        0 in the yaml.) Orientation uses the Euler-angle error (current rpy -
        target rpy, wrapped) instead of raw_diff's quaternion-based
        rotation vector, so the Euler-rate transform in step 2 is exact.

        Step 2 -- odom -> dock-point body axes at the current attitude
        (J^-1): R^T for linear velocity, T_theta^-1 for Euler rates.

        Step 3 -- dock point -> base_link (rigid body): pose = dock (+)
        inverse(dock_offset); angular velocity is the same for the whole
        body (only re-expressed in base axes); linear velocity
        v_base = v_dock - w x r_off, r_off = dock point position in
        base_link.
        """
        if self._dock_offset is None:
            return
        try:
            # hold the PID target fixed -- mvp_control zeroes
            # an axis's integral whenever its setpoint changes, so a target
            # that moves every tick (the carrot, or the raw dock estimate's
            # detection jitter) kills the z integral and the AUV floats up.
            # Only accept a new target when it moves more than the tolerance.
            desired_pos = np.asarray(desired_pos, dtype=float)
            if self._pid_held_target is None:
                self._pid_held_target = (desired_pos, desired_quat)
            else:
                held_pos, held_quat = self._pid_held_target
                dot = abs(float(np.dot(held_quat, desired_quat)))
                ang = 2.0 * math.acos(min(1.0, dot))
                if (np.linalg.norm(desired_pos - held_pos) > self._pid_target_pos_tol
                        or ang > self._pid_target_ang_tol):
                    self._pid_held_target = (desired_pos, desired_quat)
            tgt_pos, tgt_quat = self._pid_held_target
            # DOCKING aims docking_z_extra_depth below the
            # station dock point so the AUV presses onto the station. Only the
            # PID setpoint uses it; the DOCKED check keeps the real dock point.
            # Previous: replaced below (press only after lining up)
            # if self._phase == MissionState.DOCKING and self._docking_z_extra_depth > 0.0:
            #     tgt_pos = np.asarray(tgt_pos, dtype=float).copy()
            #     tgt_pos[2] -= self._docking_z_extra_depth  # z up: lower = minus
            # the extra depth starts once x and y are each within
            # docking_press_xy_tol (latched); the fixed z setpoint is built
            # from the real target and lowered by `press` further down.
            tgt_pos_real = np.asarray(tgt_pos, dtype=float)
            # Previous: replaced below (adds the line-up height)
            # press = 0.0
            # if self._phase == MissionState.DOCKING and self._docking_z_extra_depth > 0.0:
            #     if not self._docking_pressing:
            #         e_xy = (rotation_matrix_from_quaternion(*auv_quat).T
            #                 @ (np.asarray(auv_pos, dtype=float) - tgt_pos_real))[0:2]
            #         if (self._docking_press_xy_tol <= 0.0
            #                 or bool(np.all(np.abs(e_xy) <= self._docking_press_xy_tol))):
            #             self._docking_pressing = True
            #             self.get_logger().info(
            #                 f"DOCKING: x/y lined up (x={e_xy[0]:+.3f}, y={e_xy[1]:+.3f}) -> "
            #                 f"pressing {self._docking_z_extra_depth:.3f} m below the dock point")
            #     if self._docking_pressing:
            #         press = self._docking_z_extra_depth
            # if press > 0.0:
            #     tgt_pos = tgt_pos_real.copy()
            #     tgt_pos[2] -= press  # z up: lower = minus
            # DOCKING z target shift (z up). Before lining up:
            # +docking_lineup_height (wait just above the dock). Lined up = x/y
            # each within docking_press_xy_tol while z is within
            # docking_lineup_z_tol of that height (latched). After: go down and
            # press -docking_z_extra_depth. The fixed z setpoint is built from
            # the real target and shifted by z_shift further down.
            z_shift = 0.0
            if (self._phase == MissionState.DOCKING
                    and (self._docking_z_extra_depth > 0.0 or self._docking_lineup_height > 0.0)):
                # Previous: also checked during the stuck recovery
                # if not self._docking_pressing:
                if not self._docking_pressing and self._unstick_stage is None:
                    e_d = (rotation_matrix_from_quaternion(*auv_quat).T
                           @ (np.asarray(auv_pos, dtype=float) - tgt_pos_real))
                    xy_ok = (self._docking_press_xy_tol <= 0.0
                             or bool(np.all(np.abs(e_d[0:2]) <= self._docking_press_xy_tol)))
                    z_ok = (self._docking_lineup_height <= 0.0
                            or abs(float(np.asarray(auv_pos, dtype=float)[2] - tgt_pos_real[2])
                                   - self._docking_lineup_height) <= self._docking_lineup_z_tol)
                    if xy_ok and z_ok:
                        self._docking_pressing = True
                        self.get_logger().info(
                            f"DOCKING: x/y lined up (x={e_d[0]:+.3f}, y={e_d[1]:+.3f}) -> "
                            f"going down, pressing {self._docking_z_extra_depth:.3f} m "
                            f"below the dock point")
                z_shift = (-self._docking_z_extra_depth if self._docking_pressing
                           else self._docking_lineup_height)
            # stuck recovery: its own z target (hold / slow descent)
            if self._phase == MissionState.DOCKING and self._unstick_z_shift is not None:
                z_shift = self._unstick_z_shift
            if z_shift != 0.0:
                tgt_pos = tgt_pos_real.copy()
                tgt_pos[2] += z_shift

            # Step 1: dock-point target pose + desired rates, odom frame.
            auv_pos = np.asarray(auv_pos, dtype=float)
            raw_diff_pos = auv_pos - tgt_pos
            # Previous: moving carrot -- reset the PID
            # integral every tick.
            # carrot_dock_pos = auv_pos - z1_scale[0:3] * raw_diff_pos
            # carrot restored -- mvp_control no longer zeroes
            # the integral on setpoint change. desired = current - raw_diff/divisor.
            carrot_dock_pos = auv_pos - z1_scale[0:3] * raw_diff_pos
            v_dock_odom = -vel_scale[0:3] * raw_diff_pos
            # x/y speed capped at xy_max_speed (same law as the other states)
            xy_speed = float(np.linalg.norm(v_dock_odom[0:2]))
            xy_capped = self._xy_max_speed > 0.0 and xy_speed > self._xy_max_speed
            if xy_capped:
                v_dock_odom[0:2] *= self._xy_max_speed / xy_speed
            # mission-side integral on the horizontal dock
            # error (mvp_control resets its u/v integral every tick). Its
            # contribution is limited to xy_max_speed per axis.
            now_s = self._now_seconds()
            dt = (0.0 if self._dock_xy_last_time is None
                  else min(max(now_s - self._dock_xy_last_time, 0.0), 0.5))
            self._dock_xy_last_time = now_s
            if self._dock_xy_ki > 0.0:
                # Previous: integral built from far away and capped at
                # xy_max_speed -> large stored push, ~1 m overshoot
                # lim = self._xy_max_speed / self._dock_xy_ki
                # self._dock_xy_int = np.clip(self._dock_xy_int + raw_diff_pos[0:2] * dt, -lim, lim)
                # cap at dock_xy_i_max (falls back to
                # xy_max_speed when <= 0); only integrate while the horizontal
                # error is inside dock_xy_i_zone (<= 0: always), else hold it.
                i_max = self._dock_xy_i_max if self._dock_xy_i_max > 0.0 else self._xy_max_speed
                lim = i_max / self._dock_xy_ki
                if (self._dock_xy_i_zone <= 0.0
                        or float(np.linalg.norm(raw_diff_pos[0:2])) < self._dock_xy_i_zone):
                    self._dock_xy_int = np.clip(self._dock_xy_int + raw_diff_pos[0:2] * dt, -lim, lim)
                v_dock_odom[0:2] -= self._dock_xy_ki * self._dock_xy_int
            # x/y ramp feed-forward (DOCK_APPROACH only)
            if self._phase == MissionState.DOCK_APPROACH and self._dock_xy_ff is not None:
                v_dock_odom[0:2] += self._dock_xy_ff
            # current term (dock_current_k). mvp_control's u/v
            # loops are P-only (integral reset every tick), so the current
            # pushes the AUV off. Learn the extra speed needed from the speed
            # error (desired - measured, odom_graph axes) and add it.
            # Previous: learned here only (DOCK_APPROACH/DOCKING), also while capped
            # if (self._dock_current_k > 0.0 and self._ekf_linear_body is not None
            #         and self._ekf_quat is not None):
            #     dt_c = (0.0 if self._dock_current_last_time is None
            #             else min(max(now_s - self._dock_current_last_time, 0.0), 0.5))
            #     self._dock_current_last_time = now_s
            #     r_meas = rotation_matrix_from_quaternion(*self._ekf_quat)
            #     v_meas_odom = r_meas @ np.asarray(self._ekf_linear_body, dtype=float)
            #     v_err_xy = v_dock_odom[0:2] - v_meas_odom[0:2]
            #     self._dock_current = np.clip(
            #         self._dock_current + self._dock_current_k * v_err_xy * dt_c,
            #         -self._dock_current_max, self._dock_current_max)
            #     v_dock_odom[0:2] += self._dock_current
            #     self.get_logger().info(
            #         f"{self._phase.value}: current term x={self._dock_current[0]:+.3f} "
            #         f"y={self._dock_current[1]:+.3f} m/s (speed error "
            #         f"{v_err_xy[0]:+.3f}, {v_err_xy[1]:+.3f})", throttle_duration_sec=5.0)
            v_dock_odom[0:2] += self._update_current_term(v_dock_odom[0:2], xy_capped, now_s)

            cur_rpy = np.asarray(rpy_from_quaternion(*auv_quat), dtype=float)
            tgt_rpy = np.asarray(rpy_from_quaternion(*tgt_quat), dtype=float)
            e_rpy = np.array([wrap_to_pi(c - t) for c, t in zip(cur_rpy, tgt_rpy)])
            # carrot_dock_rpy = [wrap_to_pi(a) for a in cur_rpy - z1_scale[3:6] * e_rpy]
            # carrot restored (orientation)
            carrot_dock_rpy = [wrap_to_pi(a) for a in cur_rpy - z1_scale[3:6] * e_rpy]
            rpy_dot_dock = -vel_scale[3:6] * e_rpy

            # Step 2: odom -> dock-point body axes.
            r_dock = rotation_matrix_from_quaternion(*auv_quat)
            t_inv_dock = invert_euler_rate_transform(cur_rpy[0], cur_rpy[1])
            v_dock_body = r_dock.T @ v_dock_odom
            w_dock_body = t_inv_dock @ rpy_dot_dock

            # Step 3: dock point -> base_link.
            off_pos, off_quat = self._dock_offset
            # base_pos, base_quat = frames.compose(
            #     carrot_dock_pos, quaternion_from_rpy(*carrot_dock_rpy),
            #     *frames.invert(off_pos, off_quat),
            # )
            # Previous: held-target pose, replaced by the carrot below
            # base_pos, base_quat = frames.compose(
            #     tgt_pos, tgt_quat, *frames.invert(off_pos, off_quat))
            # carrot restored
            base_pos, base_quat = frames.compose(
                carrot_dock_pos, quaternion_from_rpy(*carrot_dock_rpy),
                *frames.invert(off_pos, off_quat),
            )
            r_off = rotation_matrix_from_quaternion(*off_quat)  # dock axes -> base axes
            w_base_body = r_off @ w_dock_body
            v_base_body = (r_off @ v_dock_body
                           - np.cross(w_base_body, np.asarray(off_pos, dtype=float)))

            # Previous: z now optionally constant (dock_fixed_z)
            # self._publish_direct_control_setpoint(
            #     base_pos, rpy_from_quaternion(*base_quat), v_base_body, w_base_body)
            # one z per phase, from the target itself (no
            # carrot division), set at the phase's first tick, never updated.
            # The x/y position fields are held at the target too: the helm's
            # odom -> world_ned transform is slightly tilted, so a changing
            # x/y would still change the z the controller gets (~1e-7 m) and
            # reset its integral. Teleop mode controls u/v, not x/y position,
            # so this does not change the x/y control.
            # Previous: replaced below (adds constant roll/pitch/yaw)
            # fixed_pos = None
            # if self._dock_fixed_z:
            #     if self._dock_fixed_child_z is None:
            #         self._dock_fixed_child_z = self._target_child_z(tgt_pos, tgt_quat)
            #         if self._dock_fixed_child_z is not None:
            #             self.get_logger().info(
            #                 f"{self._phase.value}: constant z setpoint "
            #                 f"{self._dock_fixed_child_z[2]:.3f} m ({self._control_child_frame}, odom)")
            #     fixed_pos = self._dock_fixed_child_z
            # self._publish_direct_control_setpoint(
            #     base_pos, rpy_from_quaternion(*base_quat), v_base_body, w_base_body,
            #     fixed_pos=fixed_pos)
            # roll/pitch/yaw held at the target the same way
            # (dock_approach_fixed_rpy / docking_fixed_rpy), so their
            # integrals are not zeroed every tick either.
            fix_rpy = (self._dock_approach_fixed_rpy if self._phase == MissionState.DOCK_APPROACH
                       else self._docking_fixed_rpy)
            fixed_pos = None
            fixed_rpy = None
            if (self._dock_fixed_z or fix_rpy) and self._dock_fixed_child_z is None:
                # Previous: built from the real target now, see `press`
                # self._dock_fixed_child_z = self._target_child_z(tgt_pos, tgt_quat)
                self._dock_fixed_child_z = self._target_child_z(tgt_pos_real, tgt_quat)
                if self._dock_fixed_child_z is not None:
                    (_x, _y, z), (r, p, y) = self._dock_fixed_child_z
                    self.get_logger().info(
                        f"{self._phase.value}: constant setpoint ({self._control_child_frame}, "
                        f"odom) z {z:.3f} m, rpy ({math.degrees(r):.1f}, {math.degrees(p):.1f}, "
                        f"{math.degrees(y):.1f}) deg -- z {'on' if self._dock_fixed_z else 'off'}, "
                        f"rpy {'on' if fix_rpy else 'off'}")
            if self._dock_fixed_child_z is not None:
                if self._dock_fixed_z:
                    fixed_pos = self._dock_fixed_child_z[0]
                if fix_rpy:
                    fixed_rpy = self._dock_fixed_child_z[1]
            # DOCKING line-up height / press (z_shift), see above
            # Previous: replaced by z_shift
            # if fixed_pos is not None and press > 0.0:
            #     fixed_pos = (fixed_pos[0], fixed_pos[1], fixed_pos[2] - press)
            if fixed_pos is not None and z_shift != 0.0:
                fixed_pos = (fixed_pos[0], fixed_pos[1], fixed_pos[2] + z_shift)
            # Previous: z/pitch/yaw integrals here (DOCK_APPROACH/DOCKING only);
            # now in _publish_direct_control_setpoint() for every state (+ roll).
            # # guidance-side z integral (dock_z_ki) -- the
            # # constant z is offset by ki*int(target z - AUV dock point z) so
            # # the P-only z loop still reaches the target. The integral stops
            # # growing at +-dock_z_i_max (anti-windup).
            # if fixed_pos is not None and self._dock_z_ki > 0.0:
            #     dt_z = (0.0 if self._dock_z_last_time is None
            #             else min(max(now_s - self._dock_z_last_time, 0.0), 0.5))
            #     self._dock_z_last_time = now_s
            #     lim_z = self._dock_z_i_max / self._dock_z_ki
            #     # Previous: now only inside dock_z_i_zone
            #     # self._dock_z_int = float(np.clip(
            #     #     self._dock_z_int - raw_diff_pos[2] * dt_z, -lim_z, lim_z))
            #     # integrate only near the target z (no windup
            #     # during the long DOCKING descent); outside, keep the value.
            #     if self._dock_z_i_zone <= 0.0 or abs(raw_diff_pos[2]) < self._dock_z_i_zone:
            #         self._dock_z_int = float(np.clip(
            #             self._dock_z_int - raw_diff_pos[2] * dt_z, -lim_z, lim_z))
            #     z_off = self._dock_z_ki * self._dock_z_int
            #     z_new = fixed_pos[2] + z_off
            #     floor_z = self._depth_floor_z()  # same depth limit as the setpoint
            #     if floor_z is not None and z_new < floor_z:
            #         z_new = floor_z
            #     fixed_pos = (fixed_pos[0], fixed_pos[1], z_new)
            #     self.get_logger().info(
            #         f"{self._phase.value}: z error {-raw_diff_pos[2]:+.3f} m, "
            #         f"z integral offset {z_off:+.3f} m", throttle_duration_sec=5.0)
            # # guidance-side pitch integral (dock_pitch_ki), same
            # # idea as z. The error is taken in the setpoint's own frame
            # # (control_child_frame): fixed pitch - current pitch of that frame
            # # (from the current AUV dock point pose). Capped at +-dock_pitch_i_max.
            # if (fixed_rpy is not None and self._dock_pitch_ki > 0.0
            #         and self._control_child_offset is not None):
            #     dt_p = (0.0 if self._dock_pitch_last_time is None
            #             else min(max(now_s - self._dock_pitch_last_time, 0.0), 0.5))
            #     self._dock_pitch_last_time = now_s
            #     cur_base_pos, cur_base_quat = frames.compose(
            #         auv_pos, auv_quat, *frames.invert(off_pos, off_quat))
            #     _cp, cur_child_quat = frames.compose(
            #         cur_base_pos, cur_base_quat, *self._control_child_offset)
            #     cur_child_pitch = rpy_from_quaternion(*cur_child_quat)[1]
            #     e_pitch = wrap_to_pi(fixed_rpy[1] - cur_child_pitch)
            #     lim_p = self._dock_pitch_i_max / self._dock_pitch_ki
            #     self._dock_pitch_int = float(np.clip(
            #         self._dock_pitch_int + e_pitch * dt_p, -lim_p, lim_p))
            #     p_off = self._dock_pitch_ki * self._dock_pitch_int
            #     fixed_rpy = (fixed_rpy[0], wrap_to_pi(fixed_rpy[1] + p_off), fixed_rpy[2])
            #     self.get_logger().info(
            #         f"{self._phase.value}: pitch error {math.degrees(e_pitch):+.2f} deg, "
            #         f"pitch integral offset {math.degrees(p_off):+.2f} deg",
            #         throttle_duration_sec=5.0)
            # # guidance-side yaw integral (dock_yaw_ki), same as
            # # pitch: fixed yaw - current yaw of control_child_frame, capped at
            # # +-dock_yaw_i_max.
            # if (fixed_rpy is not None and self._dock_yaw_ki > 0.0
            #         and self._control_child_offset is not None):
            #     dt_y = (0.0 if self._dock_yaw_last_time is None
            #             else min(max(now_s - self._dock_yaw_last_time, 0.0), 0.5))
            #     self._dock_yaw_last_time = now_s
            #     cur_base_pos, cur_base_quat = frames.compose(
            #         auv_pos, auv_quat, *frames.invert(off_pos, off_quat))
            #     _cp, cur_child_quat = frames.compose(
            #         cur_base_pos, cur_base_quat, *self._control_child_offset)
            #     cur_child_yaw = rpy_from_quaternion(*cur_child_quat)[2]
            #     e_yaw = wrap_to_pi(fixed_rpy[2] - cur_child_yaw)
            #     lim_y = self._dock_yaw_i_max / self._dock_yaw_ki
            #     self._dock_yaw_int = float(np.clip(
            #         self._dock_yaw_int + e_yaw * dt_y, -lim_y, lim_y))
            #     y_off = self._dock_yaw_ki * self._dock_yaw_int
            #     fixed_rpy = (fixed_rpy[0], fixed_rpy[1], wrap_to_pi(fixed_rpy[2] + y_off))
            #     self.get_logger().info(
            #         f"{self._phase.value}: yaw error {math.degrees(e_yaw):+.2f} deg, "
            #         f"yaw integral offset {math.degrees(y_off):+.2f} deg",
            #         throttle_duration_sec=5.0)
            self._publish_direct_control_setpoint(
                base_pos, rpy_from_quaternion(*base_quat), v_base_body, w_base_body,
                fixed_pos=fixed_pos, fixed_rpy=fixed_rpy)
        except Exception as exc:  # noqa: BLE001 -- never let this affect docking_control_node
            self.get_logger().warn(
                f"dock PID setpoint failed: {exc}", throttle_duration_sec=5.0)

    def _target_child_z(self, tgt_pos, tgt_quat):
        """pose (odom) of control_child_frame when the
        AUV's dock point sits exactly on the target pose, as
        ((x, y, z), (roll, pitch, yaw)) -- the constant setpoint of
        dock_fixed_z (z controlled; x/y only held constant, see
        _publish_dock_pid_setpoint()) and of dock_approach_fixed_rpy /
        docking_fixed_rpy. Same depth floor as
        _publish_direct_control_setpoint(). None until the TFs are known.
        """
        if self._dock_offset is None or not self._ensure_control_child_offset():
            return None
        base_pos, base_quat = frames.compose(
            tgt_pos, tgt_quat, *frames.invert(*self._dock_offset))
        floor_z = self._depth_floor_z()
        if floor_z is not None and base_pos[2] < floor_z:
            base_pos = (base_pos[0], base_pos[1], floor_z)
        child_pos, child_quat = frames.compose(base_pos, base_quat, *self._control_child_offset)
        # Previous: rpy added
        # return float(child_pos[0]), float(child_pos[1]), float(child_pos[2])
        child_rpy = rpy_from_quaternion(*child_quat)
        return ((float(child_pos[0]), float(child_pos[1]), float(child_pos[2])),
                (float(child_rpy[0]), float(child_rpy[1]), float(child_rpy[2])))

    def _int_group(self) -> str:
        """States that share one set of integrals: the search legs are one
        search, DOCKED continues DOCKING. Any other state change restarts
        the integrals."""
        if self._phase in (MissionState.SEARCH_DESCEND, MissionState.SEARCH_TURN):
            return 'SEARCH'
        if self._phase in (MissionState.DOCKING, MissionState.DOCKED):
            return 'DOCKING'
        return self._phase.value

    def _reset_integrals(self) -> None:
        # Previous: the integrals restarted here on every state change; now
        # carried across states (buoyancy / trim / thruster yaw torque),
        # reset only by _arm() (start / resume_search)
        # self._dock_z_int = 0.0
        # self._dock_roll_int = 0.0
        # self._dock_pitch_int = 0.0
        # self._dock_yaw_int = 0.0
        self._int_prev_z = None
        self._int_prev_rpy = None
        self._int_last_time = None

    def _current_child_pose(self):
        """Current pose (odom) of control_child_frame, or None."""
        if (self._ekf_pos is None or self._ekf_quat is None
                or self._control_child_offset is None):
            return None
        return frames.compose(self._ekf_pos, self._ekf_quat, *self._control_child_offset)

    def _ramp_rpy(self, tgt_rpy: np.ndarray, now_s: float) -> np.ndarray:
        """Roll/pitch/yaw setpoint (control_child_frame) moves toward
        tgt_rpy at most rpy_rate_max_deg_s; starts from the measured
        attitude."""
        tgt_rpy = np.asarray(tgt_rpy, dtype=float)
        if self._rpy_rate_max <= 0.0:
            self._rpy_ramped = tgt_rpy.copy()
            return tgt_rpy
        # each state starts from the measured attitude (the remembered
        # setpoint is in odom_graph, which jumps when the factor graph
        # re-anchors, e.g. at TRACKING)
        grp = self._int_group()
        if grp != self._rpy_group_last:
            self._rpy_group_last = grp
            self._rpy_ramped = None
        if self._rpy_ramped is None:
            cur = self._current_child_pose()
            self._rpy_ramped = (np.asarray(rpy_from_quaternion(*cur[1]), dtype=float)
                                if cur is not None else tgt_rpy.copy())
            self._rpy_ramp_last_time = now_s
        dt = min(max(now_s - self._rpy_ramp_last_time, 0.0), 0.5)
        self._rpy_ramp_last_time = now_s
        step = self._rpy_rate_max * dt
        diff = np.array([wrap_to_pi(t - r) for t, r in zip(tgt_rpy, self._rpy_ramped)])
        self._rpy_ramped = np.array([wrap_to_pi(r + d) for r, d in
                                     zip(self._rpy_ramped, np.clip(diff, -step, step))])
        return self._rpy_ramped.copy()

    def _apply_integrals(self, z_tgt: float, rpy_tgt: np.ndarray, now_s: float):
        """Guidance-side integrals on the z/roll/pitch/yaw setpoints, every
        state: setpoint = target + ki * int(target - actual), errors in
        control_child_frame. Per axis, paused (value kept) while that
        target moves faster than int_pause_z_rate / int_pause_rpy_rate_deg_s;
        z also only inside dock_z_i_zone. Carried across states (reset at
        start / resume_search). Frozen in KILL."""
        grp = self._int_group()
        if grp != self._int_group_last:
            self._reset_integrals()
            self._int_group_last = grp
        rpy_tgt = np.asarray(rpy_tgt, dtype=float)
        dt = (0.0 if self._int_last_time is None
              else min(max(now_s - self._int_last_time, 0.0), 0.5))
        self._int_last_time = now_s
        z_moving = (dt > 0.0 and self._int_prev_z is not None
                    and abs(z_tgt - self._int_prev_z) / dt > self._int_pause_z_rate)
        rpy_moving = [False, False, False]
        if dt > 0.0 and self._int_prev_rpy is not None:
            rpy_moving = [abs(wrap_to_pi(a - b)) / dt > self._int_pause_rpy_rate
                          for a, b in zip(rpy_tgt, self._int_prev_rpy)]
        self._int_prev_z = float(z_tgt)
        self._int_prev_rpy = rpy_tgt.copy()

        cur = self._current_child_pose()
        if cur is not None and self._phase != MissionState.KILL and dt > 0.0:
            cur_z = float(cur[0][2])
            cur_rpy = rpy_from_quaternion(*cur[1])
            e_z = z_tgt - cur_z
            if (self._dock_z_ki > 0.0 and not z_moving
                    and (self._dock_z_i_zone <= 0.0 or abs(e_z) < self._dock_z_i_zone)):
                lim = self._dock_z_i_max / self._dock_z_ki
                self._dock_z_int = float(np.clip(self._dock_z_int + e_z * dt, -lim, lim))
            axes = ((self._dock_roll_ki, self._dock_roll_i_max, '_dock_roll_int'),
                    (self._dock_pitch_ki, self._dock_pitch_i_max, '_dock_pitch_int'),
                    (self._dock_yaw_ki, self._dock_yaw_i_max, '_dock_yaw_int'))
            for i, (ki, i_max, name) in enumerate(axes):
                if ki > 0.0 and not rpy_moving[i]:
                    e = wrap_to_pi(rpy_tgt[i] - cur_rpy[i])
                    lim = i_max / ki
                    setattr(self, name, float(np.clip(getattr(self, name) + e * dt, -lim, lim)))
            self.get_logger().info(
                f"{self._phase.value}: z error {e_z:+.3f} m; integral offsets "
                f"z {self._dock_z_ki * self._dock_z_int:+.3f} m, "
                f"roll {math.degrees(self._dock_roll_ki * self._dock_roll_int):+.2f}, "
                f"pitch {math.degrees(self._dock_pitch_ki * self._dock_pitch_int):+.2f}, "
                f"yaw {math.degrees(self._dock_yaw_ki * self._dock_yaw_int):+.2f} deg"
                + (" (z paused: target moving)" if z_moving else ""),
                throttle_duration_sec=5.0)
        z_out = z_tgt + self._dock_z_ki * self._dock_z_int
        rpy_out = np.array([
            wrap_to_pi(rpy_tgt[0] + self._dock_roll_ki * self._dock_roll_int),
            wrap_to_pi(rpy_tgt[1] + self._dock_pitch_ki * self._dock_pitch_int),
            wrap_to_pi(rpy_tgt[2] + self._dock_yaw_ki * self._dock_yaw_int)])
        return float(z_out), rpy_out

    def _publish_direct_control_setpoint(
            self, desired_pos: tuple[float, float, float],
            desired_rpy: tuple[float, float, float],
            desired_lin_vel_body: tuple[float, float, float],
            desired_ang_vel_body: tuple[float, float, float],
            fixed_pos: Optional[tuple[float, float, float]] = None,  # see dock_fixed_z
            fixed_rpy: Optional[tuple[float, float, float]] = None,  # see *_fixed_rpy
    ) -> None:
        """Builds and publishes mvp_msgs/ControlProcess to mvp_helm's
        bhv_direct_control, for mvp_control's controlled frame
        (control_child_frame, cg_link), with frame_id = odom.
        bhv_direct_control then only has to apply the world transform
        (odom -> world_ned) -- which is all it does to the pose.

        Inputs are base_link's desired state (callers already did the
        odom->body conversion: R^T for linear, T_theta^-1 for Euler rates):
        desired_pos/desired_rpy: base_link's desired pose in odom.
        desired_lin_vel_body/desired_ang_vel_body: base_link's desired
        twist in base_link's own body axes -- (u, v, w) and (p, q, r).
        Converted here to control_child_frame (rigid body): pose = base
        (+) offset; angular velocity re-expressed in the child axes;
        linear velocity transported to the child origin (v + w x r) and
        re-expressed in the child axes.
        """
        try:
            self._maybe_request_helm_docking_state()
            if not self._ensure_control_child_offset():
                self.get_logger().warn(
                    f"PID setpoint skipped: no TF {self._base_frame} -> "
                    f"{self._control_child_frame} yet", throttle_duration_sec=5.0)
                return
            off_pos, off_quat = self._control_child_offset
            # Previous: fixed depth limit on base_link here; now the surface /
            # bottom limits are applied to the final z below.
            # # depth limit -- no PID setpoint (search, HOLD,
            # # docking, return home) deeper than max_depth_from_start.
            # floor_z = self._depth_floor_z()
            # if floor_z is not None and desired_pos[2] < floor_z:
            #     desired_pos = (desired_pos[0], desired_pos[1], floor_z)
            child_pos, child_quat = frames.compose(
                desired_pos, quaternion_from_rpy(*desired_rpy), off_pos, off_quat)
            child_rpy = rpy_from_quaternion(*child_quat)
            # base_link z -> control_child_frame z offset at this target
            # attitude, so the depth limits stay base_link limits.
            child_dz = float(child_pos[2]) - float(desired_pos[2])
            now_s = self._now_seconds()
            # target pose of control_child_frame (constant targets win)
            tgt_xyz = [float(v) for v in (fixed_pos if fixed_pos is not None else child_pos)]
            tgt_rpy = np.array(fixed_rpy if fixed_rpy is not None else child_rpy, dtype=float)
            # roll/pitch/yaw rate limit (rpy_rate_max_deg_s), every state
            tgt_rpy = self._ramp_rpy(tgt_rpy, now_s)
            # guidance-side integrals on z/roll/pitch/yaw, every state
            tgt_xyz[2], tgt_rpy = self._apply_integrals(tgt_xyz[2], tgt_rpy, now_s)
            # surface / bottom limits on the final z (base_link limits)
            tgt_xyz[2] = self._clamp_z(tgt_xyz[2] - child_dz, bottom_guard=True) + child_dz
            fixed_pos = tuple(tgt_xyz)
            fixed_rpy = tuple(float(v) for v in tgt_rpy)
            r_base_to_child = rotation_matrix_from_quaternion(*off_quat).T
            w_base = np.asarray(desired_ang_vel_body, dtype=float)
            v_child = r_base_to_child @ (np.asarray(desired_lin_vel_body, dtype=float)
                                         + np.cross(w_base, np.asarray(off_pos, dtype=float)))
            w_child = r_base_to_child @ w_base

            msg = ControlProcess()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self._odom_frame
            # Previous: labeled base_link -- mvp_helm
            # never applied base_link -> cg_link to the orientation, so the
            # PID saw a ~180 deg roll error (cg_link is base_link flipped).
            # msg.child_frame_id = self._base_frame
            msg.child_frame_id = self._control_child_frame
            msg.control_mode = 'docking'
            msg.position.x = float(child_pos[0])
            msg.position.y = float(child_pos[1])
            msg.position.z = float(child_pos[2])
            if fixed_pos is not None:  # constant position (dock_fixed_z)
                msg.position.x = float(fixed_pos[0])
                msg.position.y = float(fixed_pos[1])
                msg.position.z = float(fixed_pos[2])
            msg.orientation.x = float(child_rpy[0])
            msg.orientation.y = float(child_rpy[1])
            msg.orientation.z = float(child_rpy[2])
            if fixed_rpy is not None:  # constant orientation (*_fixed_rpy)
                msg.orientation.x = float(fixed_rpy[0])
                msg.orientation.y = float(fixed_rpy[1])
                msg.orientation.z = float(fixed_rpy[2])
            # Previous: only u/v were filled.
            # msg.velocity.x = float(desired_vel_body_xy[0])
            # msg.velocity.y = float(desired_vel_body_xy[1])
            msg.velocity.x = float(v_child[0])
            msg.velocity.y = float(v_child[1])
            msg.velocity.z = float(v_child[2])
            msg.angular_rate.x = float(w_child[0])
            msg.angular_rate.y = float(w_child[1])
            msg.angular_rate.z = float(w_child[2])
            self._direct_control_pub.publish(msg)
        except Exception as exc:  # noqa: BLE001 -- never let this affect docking_control_node
            self.get_logger().warn(
                f"direct_control setpoint publish failed: {exc}", throttle_duration_sec=5.0)

    def _publish_dock_approach_desired_actual(
            self, desired_pos: np.ndarray, desired_quat: tuple[float, float, float, float],
            auv_pos: tuple[float, float, float], auv_quat: tuple[float, float, float, float],
    ) -> None:
        """desired_odometry/actual_odometry for DOCK_APPROACH, plain odom
        frame (no twist -- dot_p_d is a heuristic feedforward baked
        straight into beta, not republished as a twist message here).
        """
        desired = Odometry()
        desired.header.stamp = self.get_clock().now().to_msg()
        desired.header.frame_id = self._odom_frame
        desired.child_frame_id = self._base_frame
        desired.pose.pose.position.x = float(desired_pos[0])
        desired.pose.pose.position.y = float(desired_pos[1])
        desired.pose.pose.position.z = float(desired_pos[2])
        desired.pose.pose.orientation.x = desired_quat[0]
        desired.pose.pose.orientation.y = desired_quat[1]
        desired.pose.pose.orientation.z = desired_quat[2]
        desired.pose.pose.orientation.w = desired_quat[3]
        self._desired_pub.publish(desired)

        actual = Odometry()
        actual.header.stamp = desired.header.stamp
        actual.header.frame_id = self._odom_frame
        actual.child_frame_id = self._base_frame
        actual.pose.pose.position.x = float(auv_pos[0])
        actual.pose.pose.position.y = float(auv_pos[1])
        actual.pose.pose.position.z = float(auv_pos[2])
        actual.pose.pose.orientation.x = auv_quat[0]
        actual.pose.pose.orientation.y = auv_quat[1]
        actual.pose.pose.orientation.z = auv_quat[2]
        actual.pose.pose.orientation.w = auv_quat[3]
        actual.twist.twist.linear.x = self._ekf_linear_body[0]
        actual.twist.twist.linear.y = self._ekf_linear_body[1]
        actual.twist.twist.linear.z = self._ekf_linear_body[2]
        actual.twist.twist.angular.x = self._ekf_angular_body[0]
        actual.twist.twist.angular.y = self._ekf_angular_body[1]
        actual.twist.twist.angular.z = self._ekf_angular_body[2]
        self._actual_pub.publish(actual)

    def _enter_kill(self, reason: str) -> None:
        """Renamed from _enter_abort() -- now recoverable, see
        _on_resume_search(). A universal safety stop: freezes the target,
        requests mvp_helm's own 'kill' state (zero-DOF, same guarantee as
        here)."""
        if self._phase == MissionState.KILL:
            return
        self._phase = MissionState.KILL
        self._target_vz = 0.0
        self._target_yaw_rate = 0.0
        # RETURN_HOME sets x/y velocity too
        self._target_vx = 0.0
        self._target_vy = 0.0
        # after a resume the rpy setpoint starts again from the measured attitude
        self._rpy_ramped = None
        self.get_logger().warn(f"-> KILL: {reason}")
        self._publish_state()
        # PID-guidance test path: hand mvp_helm to its own 'kill' state;
        # reset the one-shot flag so a later resume can request 'docking'
        # again.
        self._request_helm_state('kill')
        self._helm_docking_state_requested = False
        # also disable mvp_control -> zero thrust right away
        self._request_controller_enabled(False)

    # manual emergency stop, works from any state. If
    # already in KILL, still re-sends the stop (helm kill + controller off).
    def _on_kill(self, _msg: Empty) -> None:
        if self._phase == MissionState.KILL:
            self.get_logger().warn("kill: already in KILL -- re-sending stop")
            self._request_helm_state('kill')
            self._request_controller_enabled(False)
            return
        self._enter_kill("manual kill (kill topic)")

    def _on_resume_search(self, _msg: Empty) -> None:
        # Previous: also allowed once RETURN_HOME has arrived
        # if self._phase != MissionState.KILL:
        #     self.get_logger().warn(
        #         f"resume_search ignored -- currently {self._phase.value}, not KILL")
        #     return
        from_home = (self._phase == MissionState.RETURN_HOME
                     and self._return_home_step == 'arrived')
        if self._phase != MissionState.KILL and not from_home:
            self.get_logger().warn(
                f"resume_search ignored -- currently {self._phase.value}, "
                f"not KILL or RETURN_HOME (arrived)")
            return
        if self._ekf_pos is None or self._ekf_quat is None:
            self.get_logger().warn("resume_search ignored -- no EKF pose yet")
            return
        self.get_logger().info("resume_search -> SEARCH_DESCEND (re-armed)")
        if from_home:
            self._publish_returned_home(False)
        # Reuses _arm() exactly -- re-captures x/y/yaw/search_start_z fresh
        # from wherever the AUV is right now, same as the original startup.
        self._arm(self._now_seconds())
        # from RETURN_HOME the helm/controller are already
        # running -- only KILL needs the restart below.
        if from_home:
            return
        # Previous: helm 'kill' only transitions to 'start', so
        # requesting 'docking' directly from kill was rejected.
        # self._request_helm_state('docking')
        # re-enable mvp_control, then kill -> start -> docking
        self._request_controller_enabled(True)
        if self._request_helm_state('start', next_state='docking'):
            self._helm_docking_state_requested = True

    # ----------------------------------------------------------------- timer

    def _on_publish_timer(self) -> None:
        now_s = self._now_seconds()
        self._check_ekf_staleness(now_s)

        if not self._armed:
            if self._ekf_pos is None:
                return  # waiting for the first EKF sample to arm
            self._arm(now_s)

        # depth limit + mission/docking timeouts
        self._check_mission_limits(now_s)
        # monitoring, factorgraph dock point in odom
        self._publish_fg_dock_point_odom()

        # hold_trigger 'factorgraph' -- search until the
        # factorgraph is TRACKING (station pose known), then HOLD
        if (self._hold_trigger == 'factorgraph'
                and self._phase in (MissionState.SEARCH_DESCEND, MissionState.SEARCH_TURN)
                and self._fg_state == DockState.TRACKING):
            self.get_logger().info("factorgraph TRACKING -> HOLD")
            self._enter_hold()
        # factorgraph mode: station found again during the recovery search
        if (self._dock_pose_source == 'factorgraph'
                and self._phase == MissionState.SEARCH_WHILE_APPROACHING
                and self._fg_state == DockState.TRACKING):
            self.get_logger().info("SEARCH_WHILE_APPROACHING: factorgraph TRACKING -> HOLD")
            self._enter_hold()

        if self._phase == MissionState.SEARCH_DESCEND:
            self._tick_search_descend(now_s)
        elif self._phase == MissionState.SEARCH_TURN:
            self._tick_search_turn(now_s)
        elif self._phase == MissionState.SEARCH_WHILE_APPROACHING:
            if self._active_leg_kind == 'descend':
                self._tick_search_descend(now_s)
            else:
                self._tick_search_turn(now_s)
        elif self._phase == MissionState.HOLD:
            self._tick_hold(now_s)
        elif self._phase == MissionState.PRE_APPROACH_DESCEND:
            self._tick_pre_approach_descend(now_s)
        elif self._phase == MissionState.DOCK_APPROACH:
            self._tick_dock_approach(now_s)
            return  # publishes its own desired/actual + Z1/z2
        # Previous: DOCKED also runs _tick_docking() (keeps holding)
        # elif self._phase == MissionState.DOCKING:
        elif self._phase in (MissionState.DOCKING, MissionState.DOCKED):
            self._tick_docking(now_s)
            return  # publishes its own desired/actual + Z1/z2
        elif self._phase == MissionState.RETURN_HOME:
            self._tick_return_home(now_s)
        # KILL: target is already frozen, nothing to update.

        # Previous: fixed depth limit only
        # floor_z = self._depth_floor_z()
        # if floor_z is not None and self._target_z < floor_z:
        #     self._target_z = floor_z
        #     self._target_vz = max(self._target_vz, 0.0)
        # surface and bottom limits (bottom: DVL altitude guard)
        clamped_z = self._clamp_z(self._target_z, bottom_guard=True)
        if clamped_z != self._target_z:
            self._target_z = clamped_z
            self._target_vz = 0.0

        # PID-path x/y hold in the search states and HOLD
        pid_xy_vel = None
        # Previous: PRE_APPROACH_DESCEND also holds x/y
        # if self._phase in (MissionState.SEARCH_DESCEND, MissionState.SEARCH_TURN,
        #                    MissionState.SEARCH_WHILE_APPROACHING, MissionState.HOLD):
        # Previous: xy_hold_gain*e + xy_hold_ki*int(e), no current term,
        # RETURN_HOME separate
        # if self._phase in (MissionState.SEARCH_DESCEND, MissionState.SEARCH_TURN,
        #                    MissionState.SEARCH_WHILE_APPROACHING, MissionState.HOLD,
        #                    MissionState.PRE_APPROACH_DESCEND):
        #     pid_xy_vel = self._xy_hold_velocity(now_s)
        # one x/y law: clip(error / xy_divisor, xy_max_speed) + current term
        # (RETURN_HOME adds its moving target's own speed)
        if self._phase in (MissionState.SEARCH_DESCEND, MissionState.SEARCH_TURN,
                           MissionState.SEARCH_WHILE_APPROACHING, MissionState.HOLD,
                           MissionState.PRE_APPROACH_DESCEND, MissionState.RETURN_HOME):
            ff = self._return_home_ff if self._phase == MissionState.RETURN_HOME else None
            v = self._xy_speed_command(
                np.array([self._target_x - self._ekf_pos[0], self._target_y - self._ekf_pos[1]]),
                self._xy_divisor, now_s, ff=ff)
            pid_xy_vel = (float(v[0]), float(v[1]))

        self._publish_desired()
        self._publish_actual()
        # Full 6-DOF desired state -- roll/pitch/vx/vy/roll_rate/pitch_rate
        # stay 0 throughout phase 1 -- nothing else uses them right now,
        # kept generic so a future phase can reuse this same publish path.
        self._compute_and_publish_tracking_(
            desired_pos=(self._target_x, self._target_y, self._target_z),
            desired_rpy=(self._target_roll, self._target_pitch, self._target_yaw),
            desired_pos_dot=(self._target_vx, self._target_vy, self._target_vz),
            desired_rpy_dot=(self._target_roll_rate, self._target_pitch_rate, self._target_yaw_rate),
            pid_xy_vel_odom=pid_xy_vel,
        )

    # safety limits + x/y hold ----------------------------

    def _depth_floor_z(self) -> Optional[float]:
        """Deepest allowed odom z (z up): mission start depth minus
        max_depth_from_start. None before the mission has started."""
        if self._mission_start_z is None or self._max_depth_from_start <= 0.0:
            return None
        return self._mission_start_z - self._max_depth_from_start

    def _surface_limit_z(self) -> Optional[float]:
        """Shallowest allowed odom z (z up): never shallower than
        max(mission start depth, min_depth). None before the start."""
        if self._mission_start_z is None:
            return None
        return min(self._mission_start_z, -self._min_depth)

    def _bottom_limit_z(self) -> Optional[float]:
        """Deepest allowed odom z with the DVL guard: min_altitude above the
        bottom (bottom = current z - altitude), and never deeper than
        _depth_floor_z(). Altitude missing/old -> _depth_floor_z() only."""
        floor_z = self._depth_floor_z()
        if (self._min_altitude > 0.0 and self._altitude is not None
                and self._ekf_pos is not None
                and self._now_seconds() - self._altitude_time <= self._altitude_timeout):
            dvl_z = float(self._ekf_pos[2]) - self._altitude + self._min_altitude
            floor_z = dvl_z if floor_z is None else max(floor_z, dvl_z)
        return floor_z

    def _bottom_guard_active(self) -> bool:
        """The DVL sees the station, not the floor, near the dock."""
        return self._phase not in (MissionState.DOCK_APPROACH, MissionState.DOCKING,
                                   MissionState.DOCKED)

    def _clamp_z(self, z: float, bottom_guard: bool) -> float:
        """z inside the surface limit and the bottom limit (DVL guard when
        bottom_guard and the state allows it, else max_depth_from_start).
        If the two cross (very shallow water) the bottom limit wins."""
        ceil_z = self._surface_limit_z()
        if ceil_z is not None and z > ceil_z:
            z = ceil_z
        floor_z = (self._bottom_limit_z() if bottom_guard and self._bottom_guard_active()
                   else self._depth_floor_z())
        if floor_z is not None and z < floor_z:
            z = floor_z
        return float(z)

    def _update_current_term(self, v_des_xy: np.ndarray, capped: bool, now_s: float) -> np.ndarray:
        """Current term c (odom_graph x/y): c += dock_current_k * (desired -
        measured speed) * dt, capped at +-dock_current_max per axis. Kept
        across all states. Not learned while the speed command is at the
        xy_max_speed cap (the AUV can't reach it anyway) or in KILL."""
        dt_c = (0.0 if self._dock_current_last_time is None
                else min(max(now_s - self._dock_current_last_time, 0.0), 0.5))
        self._dock_current_last_time = now_s
        if (self._dock_current_k <= 0.0 or self._ekf_linear_body is None
                or self._ekf_quat is None):
            return np.zeros(2)
        if not capped and self._phase != MissionState.KILL:
            r_meas = rotation_matrix_from_quaternion(*self._ekf_quat)
            v_meas_odom = r_meas @ np.asarray(self._ekf_linear_body, dtype=float)
            v_err_xy = np.asarray(v_des_xy, dtype=float) - v_meas_odom[0:2]
            self._dock_current = np.clip(
                self._dock_current + self._dock_current_k * v_err_xy * dt_c,
                -self._dock_current_max, self._dock_current_max)
        self.get_logger().info(
            f"{self._phase.value}: current term x={self._dock_current[0]:+.3f} "
            f"y={self._dock_current[1]:+.3f} m/s{' (capped, not learning)' if capped else ''}",
            throttle_duration_sec=5.0)
        return self._dock_current.copy()

    def _xy_speed_command(self, e_xy: np.ndarray, divisor: float, now_s: float,
                          ff: Optional[np.ndarray] = None) -> np.ndarray:
        """x/y speed (odom_graph) for every state:
        clip(e_xy / divisor, xy_max_speed) [+ ff] + current term."""
        v = (np.asarray(e_xy, dtype=float) / divisor if divisor > 0.0 else np.zeros(2))
        speed = float(np.linalg.norm(v))
        capped = self._xy_max_speed > 0.0 and speed > self._xy_max_speed
        if capped:
            v *= self._xy_max_speed / speed
        if ff is not None:
            v = v + np.asarray(ff, dtype=float)
        return v + self._update_current_term(v, capped, now_s)

    def _check_mission_limits(self, now_s: float) -> None:
        """KILL (any state) when the mission has run mission_timeout, when
        docking hasn't been accomplished within docking_timeout, or when
        the AUV is more than max_depth_kill_margin past the depth limit."""
        if self._phase == MissionState.KILL or self._mission_start_time is None:
            return
        elapsed = now_s - self._mission_start_time
        if self._mission_timeout > 0.0 and elapsed > self._mission_timeout:
            self._enter_kill(f"mission timeout ({self._mission_timeout:.0f} s)")
            return
        if (self._docking_timeout > 0.0 and not self._docking_accomplished
                and elapsed > self._docking_timeout):
            self._enter_kill(f"docking not accomplished within {self._docking_timeout:.0f} s")
            return
        floor_z = self._depth_floor_z()
        if (floor_z is not None and self._ekf_pos is not None
                and self._ekf_pos[2] < floor_z - self._max_depth_kill_margin):
            depth = self._mission_start_z - self._ekf_pos[2]
            self._enter_kill(
                f"depth limit exceeded ({depth:.2f} m below start > "
                f"{self._max_depth_from_start:.1f} m + {self._max_depth_kill_margin:.1f} m)")

    # Previous x/y law of the search states/HOLD (not used now, see
    # _xy_speed_command()).
    def _xy_hold_velocity(self, now_s: float) -> tuple[float, float]:
        """Desired x/y velocity (odom) holding _target_x/_target_y:
        xy_hold_gain*e + xy_hold_ki*int(e), e = target - EKF, total
        capped at xy_max_speed; the integral is limited so its part alone
        never exceeds xy_max_speed."""
        if self._ekf_pos is None:
            return 0.0, 0.0
        dt = 0.0 if self._xy_hold_last_time is None else min(max(now_s - self._xy_hold_last_time, 0.0), 0.5)
        self._xy_hold_last_time = now_s
        e = np.array([self._target_x - self._ekf_pos[0], self._target_y - self._ekf_pos[1]])
        if self._xy_hold_ki > 0.0:
            lim = self._xy_max_speed / self._xy_hold_ki
            self._xy_hold_int = np.clip(self._xy_hold_int + e * dt, -lim, lim)
        v = self._xy_hold_gain * e + self._xy_hold_ki * self._xy_hold_int
        speed = float(np.linalg.norm(v))
        if speed > self._xy_max_speed > 0.0:
            v *= self._xy_max_speed / speed
        return float(v[0]), float(v[1])

    def _check_ekf_staleness(self, now_s: float) -> None:
        if self._phase == MissionState.KILL:
            return
        if self._ekf_last_time is None:
            if (now_s - self._node_start_time) > self._ekf_stale_timeout:
                self._enter_kill("EKF odometry never received")
            return
        age = now_s - self._ekf_last_time
        if age > self._ekf_stale_timeout:
            self._enter_kill(f"EKF odometry stale ({age:.2f}s > {self._ekf_stale_timeout:.2f}s)")

    # Previous: down only
    # def _tick_search_descend(self, now_s: float) -> None:
    #     elapsed = now_s - self._leg_entry_time
    #     dist = self._search_descend_speed * elapsed
    #     remaining = self._leg_entry_z - self._descend_target_z  # positive: target is deeper
    #     if dist >= remaining:
    #         self._target_z = self._descend_target_z
    #         self._start_turn_leg(now_s)
    #         return
    #     self._target_z = self._leg_entry_z - dist
    #     self._target_vz = -self._search_descend_speed
    def _tick_search_descend(self, now_s: float) -> None:
        """z moves from the leg entry depth to _descend_target_z (down or
        up) at search_descend_speed, then the turn starts -- or, for the
        SEARCH_WHILE_APPROACHING 'return' stage, the 'up' legs start."""
        elapsed = now_s - self._leg_entry_time
        dist = self._search_descend_speed * elapsed
        delta = self._descend_target_z - self._leg_entry_z
        if dist >= abs(delta):
            self._target_z = self._descend_target_z
            self._target_vz = 0.0
            if (self._phase == MissionState.SEARCH_WHILE_APPROACHING
                    and self._swa_stage == 'return'):
                self._swa_start_up(now_s)
                return
            self._start_turn_leg(now_s)
            return
        sign = math.copysign(1.0, delta)
        self._target_z = self._leg_entry_z + sign * dist
        self._target_vz = sign * self._search_descend_speed

    def _tick_candidate_probe(self, now_s: float) -> bool:
        """Viewpoint probe (see candidate_probe_z_amplitude). True while
        probing (the caller skips the turn this tick)."""
        tag_in_view = (self._last_tag_time is not None
                       and now_s - self._last_tag_time <= self._probe_tag_lost)
        candidate = self._fg_state == DockState.CANDIDATE
        if not self._probe_active:
            if (self._probe_z_amp <= 0.0 or self._hold_trigger != 'factorgraph'
                    or self._probe_used_leg or not candidate or not tag_in_view):
                return False
            self._probe_active = True
            self._probe_used_leg = True
            self._probe_stage = 'probe'
            self._probe_start = now_s
            self._probe_center_z = self._target_z
            self.get_logger().info(
                f"{self._phase.value}: factor graph CANDIDATE with a tag in view -> "
                f"stop turning, z +-{self._probe_z_amp:.2f} m around "
                f"{self._probe_center_z:.2f} (viewpoint change)")
        # Previous: probe only, ended after candidate_probe_max_time
        # elapsed = now_s - self._probe_start
        # if not candidate or not tag_in_view or elapsed > self._probe_max_time:
        #     self._probe_active = False
        #     self._target_z = self._probe_center_z
        #     self._target_vz = 0.0
        #     self._leg_turn_last = now_s
        #     why = ('not CANDIDATE any more' if not candidate else
        #            'tag lost' if not tag_in_view else f'{self._probe_max_time:.0f} s')
        #     self.get_logger().info(f"{self._phase.value}: probe ended ({why}) -> turning again")
        #     return False
        elapsed = now_s - self._probe_start
        why = None
        if not candidate:
            why = 'not CANDIDATE any more'
        elif not tag_in_view:
            why = 'tag lost'
        elif self._probe_stage == 'probe' and elapsed > self._probe_max_time:
            # still CANDIDATE: step forward (toward the tags) and probe again
            rng = (float(np.linalg.norm(self._latest_dock_base_pos))
                   if self._latest_dock_base_pos is not None else None)
            if self._probe_steps >= self._max_steps:
                why = f'{self._probe_max_time:.0f} s, {self._probe_steps} forward steps done'
            elif rng is not None and rng < self._min_tag_range:
                why = f'{self._probe_max_time:.0f} s, tag {rng:.2f} m away (too close to step)'
            else:
                yaw = yaw_from_quaternion(*self._ekf_quat)
                self._target_x += self._step_distance * math.cos(yaw)
                self._target_y += self._step_distance * math.sin(yaw)
                self._probe_steps += 1
                self._probe_stage = 'step'
                self._step_start = now_s
                self._target_z = self._probe_center_z
                self._target_vz = 0.0
                self.get_logger().info(
                    f"{self._phase.value}: still CANDIDATE after the probe -> forward step "
                    f"{self._probe_steps}/{self._max_steps} ({self._step_distance:.2f} m, "
                    f"tag {'?' if rng is None else f'{rng:.2f}'} m away)")
        if why is not None:
            self._probe_active = False
            self._target_z = self._probe_center_z
            self._target_vz = 0.0
            self._leg_turn_last = now_s
            self.get_logger().info(f"{self._phase.value}: probe ended ({why}) -> turning again")
            return False
        self._target_yaw_rate = 0.0
        if self._probe_stage == 'step':
            # forward step: x/y target moved, z and yaw held
            err = math.hypot(self._target_x - self._ekf_pos[0], self._target_y - self._ekf_pos[1])
            if err <= self._step_tol or now_s - self._step_start > self._step_timeout:
                self._probe_stage = 'probe'
                self._probe_start = now_s
                self._probe_center_z = self._target_z
                self.get_logger().info(
                    f"{self._phase.value}: forward step done ({err:.2f} m from its target) "
                    f"-> probing again")
            return True
        z_off, vz = triangle_wave(elapsed, self._probe_z_amp, self._probe_z_speed)
        self._target_z = self._probe_center_z + z_off
        self._target_vz = vz
        self._target_yaw_rate = 0.0
        return True

    def _tick_search_turn(self, now_s: float) -> None:
        # Previous: turned angle now integrated, so the rate can
        # change mid-leg (slower while the factorgraph is CANDIDATE)
        # elapsed = now_s - self._leg_entry_time
        # turned = self._search_turn_rate * elapsed
        if self._tick_candidate_probe(now_s):
            return  # probing: yaw held, z moving up/down
        rate = self._search_turn_rate
        if (self._hold_trigger == 'factorgraph' and self._search_turn_rate_candidate > 0.0
                and self._fg_state == DockState.CANDIDATE):
            rate = self._search_turn_rate_candidate
        # tag in view right now -> slowest rate
        if (self._hold_trigger == 'factorgraph' and self._search_turn_rate_tag_visible > 0.0
                and self._last_tag_time is not None
                and (now_s - self._last_tag_time) <= self._search_turn_tag_visible_window):
            rate = self._search_turn_rate_tag_visible
        dt = (0.0 if self._leg_turn_last is None
              else min(max(now_s - self._leg_turn_last, 0.0), 0.5))
        self._leg_turn_last = now_s
        self._leg_turned += rate * dt
        turned = self._leg_turned
        if turned >= 2.0 * math.pi:
            # Previous: no depth-limit clipping
            # if self._is_last_leg(self._leg_index):
            if self._is_last_leg(self._leg_index) or self._leg_at_limit:
                self._active_search_on_exhausted()
            else:
                self._leg_index += 1
                self._start_descend_leg(now_s)
            return
        self._target_yaw = wrap_to_pi(self._leg_entry_yaw + turned)
        # self._target_yaw_rate = self._search_turn_rate
        self._target_yaw_rate = rate

    # Previous design: provisional HOLD (not yet debounce-confirmed) crept
    # back slowly on whichever single axis (z or yaw) was active when the
    # tag was first seen, if it was lost again before confirmation.
    # Replaced by the reacquire-wobble version below -- entry now always
    # requires tag_debounce_count consecutive detections already, so HOLD
    # starts "confirmed" by construction; this only mattered for the old
    # first-detection-triggers-HOLD design.
    #
    # def _tick_hold(self, now_s: float) -> None:
    #     if self._hold_confirmed:
    #         self._target_vz = 0.0
    #         self._target_yaw_rate = 0.0
    #         return
    #
    #     lost = (self._last_tag_time is None) or (
    #         (now_s - self._last_tag_time) > self._tag_detection_gap)
    #
    #     if not lost:
    #         if self._hold_creeping:
    #             self._hold_creeping = False
    #             self.get_logger().info("Tag re-detected during HOLD -> holding here")
    #         self._target_vz = 0.0
    #         self._target_yaw_rate = 0.0
    #         return
    #
    #     if not self._hold_creeping:
    #         self._hold_creeping = True
    #         self._hold_creep_start_time = now_s
    #         self._hold_creep_start_value = (
    #             self._target_z if self._hold_axis == 'z' else self._target_yaw)
    #         self.get_logger().info(
    #             f"Lost tag during provisional HOLD -> creeping back on {self._hold_axis} "
    #             f"at {self._hold_creep_fraction:.2f}x the search rate"
    #         )
    #
    #     elapsed = now_s - self._hold_creep_start_time
    #     if self._hold_axis == 'z':
    #         creep_speed = self._hold_creep_fraction * self._search_descend_speed
    #         self._target_z = self._hold_creep_start_value + creep_speed * elapsed
    #         self._target_vz = creep_speed
    #         self._target_yaw_rate = 0.0
    #     else:
    #         creep_rate = self._hold_creep_fraction * self._search_turn_rate
    #         self._target_yaw = wrap_to_pi(self._hold_creep_start_value - creep_rate * elapsed)
    #         self._target_yaw_rate = -creep_rate
    #         self._target_vz = 0.0

    # Reacquire-wobble design (previous version of this method): if the tag
    # was lost, actively search nearby with a triangle-wave wobble in z/yaw
    # around the confirmed pose. Replaced by simply never moving the
    # target at all -- the desired pose stays exactly at the confirmed
    # sighting forever, so the tracking controller pulls the AUV straight
    # back there on its own if it drifts ("go back to the previous
    # state"), no active search motion needed.
    #
    # def _tick_hold(self, now_s: float) -> None:
    #     lost = (self._last_tag_time is None) or (
    #         (now_s - self._last_tag_time) > self._hold_lost_timeout)
    #
    #     if not lost:
    #         if self._hold_reacquiring:
    #             self._hold_reacquiring = False
    #             self._target_z = self._hold_z_center
    #             self._target_yaw = self._hold_yaw_center
    #             self.get_logger().info("Tag reacquired during HOLD -> holding here")
    #         self._target_vz = 0.0
    #         self._target_yaw_rate = 0.0
    #         return
    #
    #     if not self._hold_reacquiring:
    #         self._hold_reacquiring = True
    #         self._hold_reacquire_start_time = now_s
    #         self.get_logger().info(
    #             "Tag lost during HOLD -> searching nearby "
    #             f"(z +-{self._hold_reacquire_z_amplitude:.2f} m, "
    #             f"yaw +-{math.degrees(self._hold_reacquire_yaw_amplitude):.0f} deg)"
    #         )
    #
    #     elapsed = now_s - self._hold_reacquire_start_time
    #     z_offset, vz = triangle_wave(
    #         elapsed, self._hold_reacquire_z_amplitude, self._hold_reacquire_z_speed)
    #     yaw_offset, yaw_rate = triangle_wave(
    #         elapsed, self._hold_reacquire_yaw_amplitude, self._hold_reacquire_yaw_rate)
    #     self._target_z = self._hold_z_center + z_offset
    #     self._target_yaw = wrap_to_pi(self._hold_yaw_center + yaw_offset)
    #     self._target_vz = vz
    #     self._target_yaw_rate = yaw_rate

    def _tick_hold(self, now_s: float) -> None:
        """HOLD is the terminal state of the search mission: the desired
        pose never moves from the pose that confirmed the tag sighting,
        tag visible or not. If the AUV has drifted off that pose (and so
        lost the tag), the tracking controller pulls it straight back
        there on its own -- no active search motion.
        """
        self._target_vz = 0.0
        self._target_yaw_rate = 0.0
        # automatic HOLD -> DOCK_APPROACH, once the dock
        # pose source has a pose (factorgraph: TRACKING)
        # stay in HOLD at least hold_approach_delay s
        if (self._hold_entry_time is not None
                and now_s - self._hold_entry_time < self._hold_approach_delay):
            return
        if self._auto_start_approach and self._dock_target_odom() is not None:
            # Previous: optional PRE_APPROACH_DESCEND first
            # self.get_logger().info("auto_start_approach: dock pose available -> DOCK_APPROACH")
            # self._enter_dock_approach()
            if self._pre_approach_enabled:
                self.get_logger().info(
                    "auto_start_approach: dock pose available -> PRE_APPROACH_DESCEND")
                self._enter_pre_approach_descend(now_s)
            else:
                self.get_logger().info("auto_start_approach: dock pose available -> DOCK_APPROACH")
                self._enter_dock_approach()
            return
        # recovery -- no dock pose (factorgraph not TRACKING)
        # hold_recover_wait s after HOLD -> sweep yaw +-hold_recover_amp around
        # the HOLD yaw at hold_recover_rate; pause while the tag is in view so
        # the factorgraph can collect frames.
        if (self._hold_recover_wait > 0.0 and self._hold_entry_time is not None
                and now_s - self._hold_entry_time >= self._hold_recover_wait
                and self._dock_target_odom() is None):
            if not self._hold_recover_active:
                self._hold_recover_active = True
                self.get_logger().info(
                    f"HOLD: no dock pose after {self._hold_recover_wait:.0f} s -> yaw sweep "
                    f"+-{math.degrees(self._hold_recover_amp):.0f} deg at "
                    f"{math.degrees(self._hold_recover_rate):.0f} deg/s")
            dt = (0.0 if self._hold_recover_last is None
                  else min(max(now_s - self._hold_recover_last, 0.0), 0.5))
            self._hold_recover_last = now_s
            tag_in_view = (self._last_tag_time is not None
                           and now_s - self._last_tag_time < self._hold_recover_tag_pause)
            if tag_in_view:
                self._target_yaw_rate = 0.0  # keep looking at the tag
                return
            self._hold_recover_offset += self._hold_recover_dir * self._hold_recover_rate * dt
            if abs(self._hold_recover_offset) >= self._hold_recover_amp:
                self._hold_recover_offset = math.copysign(
                    self._hold_recover_amp, self._hold_recover_offset)
                self._hold_recover_dir = -self._hold_recover_dir
            self._target_yaw = wrap_to_pi(self._hold_yaw_center + self._hold_recover_offset)
            self._target_yaw_rate = self._hold_recover_dir * self._hold_recover_rate

    # PRE_APPROACH_DESCEND ----------------------------------

    def _enter_pre_approach_descend(self, now_s: float) -> None:
        """Go straight down pre_approach_descend m from the HOLD depth (x/y
        and yaw held), clamped at the depth limit. See pre_approach_enabled."""
        self._phase = MissionState.PRE_APPROACH_DESCEND
        # x/y held where the AUV is at the start of this state
        if self._ekf_pos is not None:
            self._target_x = float(self._ekf_pos[0])
            self._target_y = float(self._ekf_pos[1])
        self._pre_approach_start_z = self._target_z
        target = self._target_z - self._pre_approach_descend
        # absolute target depth instead (odom z = -depth, from
        # the absolute pressure depth); never goes up if already deeper.
        if self._pre_approach_target_depth > 0.0:
            target = min(-self._pre_approach_target_depth, self._target_z)
        floor_z = self._depth_floor_z()
        if floor_z is not None and target < floor_z:
            target = floor_z
        self._pre_approach_target_z = target
        self._pre_approach_start_time = now_s
        self._pre_approach_in_since = None
        self._pre_approach_z_int = 0.0  # fresh z integral
        self._pre_approach_z_last_time = None
        self._target_vz = 0.0
        self._target_yaw_rate = 0.0
        self.get_logger().info(
            f"-> PRE_APPROACH_DESCEND: z {self._pre_approach_start_z:.2f} -> "
            f"{self._pre_approach_target_z:.2f} m at {self._pre_approach_z_speed:.2f} m/s")
        self._publish_state()

    # Previous: own z integral after the ramp; no bottom guard
    # def _tick_pre_approach_descend(self, now_s: float) -> None:
    #     self._target_yaw_rate = 0.0
    #     dist = self._pre_approach_z_speed * (now_s - self._pre_approach_start_time)
    #     remaining = self._pre_approach_start_z - self._pre_approach_target_z
    #     if dist >= remaining:
    #         # Previous: plus the guidance z integral below
    #         # self._target_z = self._pre_approach_target_z
    #         self._target_vz = 0.0
    #         # guidance-side z integral (same dock_z_ki /
    #         # dock_z_i_max / dock_z_i_zone as DOCK_APPROACH) -- mvp_control's z
    #         # integral is zeroed by the helm's odom_graph conversion, P alone
    #         # sat ~18 cm above the target.
    #         dt_z = (0.0 if self._pre_approach_z_last_time is None
    #                 else min(max(now_s - self._pre_approach_z_last_time, 0.0), 0.5))
    #         self._pre_approach_z_last_time = now_s
    #         z_off = 0.0
    #         if self._dock_z_ki > 0.0 and self._ekf_pos is not None:
    #             e_z = self._pre_approach_target_z - self._ekf_pos[2]
    #             if self._dock_z_i_zone <= 0.0 or abs(e_z) < self._dock_z_i_zone:
    #                 lim_z = self._dock_z_i_max / self._dock_z_ki
    #                 self._pre_approach_z_int = float(np.clip(
    #                     self._pre_approach_z_int + e_z * dt_z, -lim_z, lim_z))
    #             z_off = self._dock_z_ki * self._pre_approach_z_int
    #             self.get_logger().info(
    #                 f"PRE_APPROACH_DESCEND: z error {e_z:+.3f} m, "
    #                 f"z integral offset {z_off:+.3f} m", throttle_duration_sec=5.0)
    #         self._target_z = self._pre_approach_target_z + z_off
    #     else:
    #         self._target_z = self._pre_approach_start_z - dist
    #         self._target_vz = -self._pre_approach_z_speed
    #         return
    #     if self._ekf_pos is None:
    #         return
    #     if abs(self._ekf_pos[2] - self._pre_approach_target_z) <= self._pre_approach_z_tol:
    #         if self._pre_approach_in_since is None:
    #             self._pre_approach_in_since = now_s
    #             self.get_logger().info(
    #                 f"PRE_APPROACH_DESCEND: depth reached, settling "
    #                 f"{self._pre_approach_settle_time:.0f} s")
    #         elif now_s - self._pre_approach_in_since >= self._pre_approach_settle_time:
    #             self.get_logger().info("PRE_APPROACH_DESCEND -> DOCK_APPROACH")
    #             self._enter_dock_approach()
    #     else:
    #         self._pre_approach_in_since = None

    def _tick_pre_approach_descend(self, now_s: float) -> None:
        """z ramps from the entry depth to the pre-approach target at
        pre_approach_z_speed, then holds it (z integral: see
        _apply_integrals()). A shallower bottom limit (DVL guard) becomes
        the target. Within pre_approach_z_tol for pre_approach_settle_time
        -> DOCK_APPROACH."""
        self._target_yaw_rate = 0.0
        target_z = self._clamp_z(self._pre_approach_target_z, bottom_guard=True)
        dist = self._pre_approach_z_speed * (now_s - self._pre_approach_start_time)
        remaining = self._pre_approach_start_z - target_z
        if dist >= remaining:
            self._target_z = target_z
            self._target_vz = 0.0
        else:
            self._target_z = self._pre_approach_start_z - dist
            self._target_vz = -self._pre_approach_z_speed
            return
        if self._ekf_pos is None:
            return
        if abs(self._ekf_pos[2] - target_z) <= self._pre_approach_z_tol:
            if self._pre_approach_in_since is None:
                self._pre_approach_in_since = now_s
                self.get_logger().info(
                    f"PRE_APPROACH_DESCEND: depth reached (z={target_z:.2f}), settling "
                    f"{self._pre_approach_settle_time:.0f} s")
            elif now_s - self._pre_approach_in_since >= self._pre_approach_settle_time:
                self.get_logger().info("PRE_APPROACH_DESCEND -> DOCK_APPROACH")
                self._enter_dock_approach()
        else:
            self._pre_approach_in_since = None

    # RETURN_HOME ------------------------------------------

    def _on_return_home(self, _msg: Empty) -> None:
        if self._phase in (MissionState.KILL, MissionState.RETURN_HOME):
            self.get_logger().warn(
                f"return_home ignored -- currently {self._phase.value}")
            return
        if (not self._armed or self._home_pos is None
                or self._ekf_pos is None or self._ekf_quat is None):
            self.get_logger().warn("return_home ignored -- no start point / EKF pose yet")
            return
        self._enter_return_home()

    def _enter_return_home(self) -> None:
        """Start from wherever the AUV is right now (EKF pose, roll/pitch
        0), rise to the start depth first, then move horizontally and turn
        to the start x/y/yaw (see _tick_return_home())."""
        self._phase = MissionState.RETURN_HOME
        self._return_home_ff = np.zeros(2)
        self._home_since = None
        self._home_out_since = None
        self._publish_returned_home(False)
        self._return_home_step = 'rise'
        self._return_home_last_time = self._now_seconds()
        self._target_x = float(self._ekf_pos[0])
        self._target_y = float(self._ekf_pos[1])
        self._target_z = float(self._ekf_pos[2])
        self._target_roll = 0.0
        self._target_pitch = 0.0
        self._target_yaw = yaw_from_quaternion(*self._ekf_quat)
        self.get_logger().info(
            f"-> RETURN_HOME: rising to start depth {self._home_pos[2]:.2f} m first")
        self._publish_state()

    def _check_home_reached(self, now_s: float) -> None:
        """RETURN_HOME arrival: x/y each within return_home_tol (AUV axes),
        z within return_home_z_tol, roll/pitch within return_home_rp_tol_deg
        of 0 and yaw within return_home_yaw_tol_deg of the start yaw, for
        return_home_hold_time s; the timer restarts only after
        return_home_grace_time s outside. -> 'arrived', returned_home = true."""
        hx, hy, hz = self._home_pos
        r = rotation_matrix_from_quaternion(*self._ekf_quat)
        e_body = r.T @ (np.asarray(self._ekf_pos, dtype=float) - np.array([hx, hy, hz]))
        roll, pitch, yaw = rpy_from_quaternion(*self._ekf_quat)
        yaw_err = wrap_to_pi(yaw - self._home_yaw)
        inside = (abs(e_body[0]) <= self._return_home_tol
                  and abs(e_body[1]) <= self._return_home_tol
                  and abs(float(self._ekf_pos[2]) - hz) <= self._return_home_z_tol
                  and abs(wrap_to_pi(roll)) <= self._return_home_rp_tol
                  and abs(wrap_to_pi(pitch)) <= self._return_home_rp_tol
                  and abs(yaw_err) <= self._return_home_yaw_tol)
        if not inside:
            if self._home_since is not None:
                if self._home_out_since is None:
                    self._home_out_since = now_s
                elif now_s - self._home_out_since > self._return_home_grace_time:
                    self._home_since = None
                    self._home_out_since = None
            return
        self._home_out_since = None
        if self._home_since is None:
            self._home_since = now_s
        elif now_s - self._home_since >= self._return_home_hold_time:
            self._return_home_step = 'arrived'
            self.get_logger().info(
                f"RETURN_HOME: home reached (x={e_body[0]:+.3f} y={e_body[1]:+.3f} "
                f"z={float(self._ekf_pos[2]) - hz:+.3f} m, roll={math.degrees(roll):+.1f} "
                f"pitch={math.degrees(pitch):+.1f} yaw={math.degrees(yaw_err):+.1f} deg "
                f"for {self._return_home_hold_time:.0f} s) -> holding there")
            self._publish_returned_home(True)

    def _tick_return_home(self, now_s: float) -> None:
        """Ramps the target (same idea as the search ramps, so both the RBF
        and the PID path can follow it):
          'rise'    -- z only, at return_home_z_speed, x/y/yaw held.
          'move'    -- x/y in a straight line at return_home_speed, yaw
                       turns to the start yaw at return_home_yaw_rate.
          'arrived' -- target = start point, hold there.
        The PID path (helm 'teleop' mode) controls u/v, not x/y, so a
        x/y pull, return_home_xy_gain * (target - actual), is added to the
        desired x/y velocity in every step (capped at return_home_speed).
        """
        dt = max(0.0, now_s - self._return_home_last_time)
        self._return_home_last_time = now_s
        hx, hy, hz = self._home_pos
        ff_vx = ff_vy = 0.0
        self._target_vz = 0.0
        self._target_yaw_rate = 0.0

        if self._return_home_step == 'rise':
            dz = hz - self._target_z
            step = self._return_home_z_speed * dt
            if abs(dz) <= step:
                self._target_z = hz
                self._return_home_step = 'move'
                self.get_logger().info("RETURN_HOME: start depth reached -> moving horizontally")
            else:
                sign = math.copysign(1.0, dz)
                self._target_z += sign * step
                self._target_vz = sign * self._return_home_z_speed

        elif self._return_home_step == 'move':
            dx, dy = hx - self._target_x, hy - self._target_y
            dist = math.hypot(dx, dy)
            step = self._return_home_speed * dt
            if dist <= step:
                self._target_x, self._target_y = hx, hy
            else:
                ux, uy = dx / dist, dy / dist
                self._target_x += ux * step
                self._target_y += uy * step
                ff_vx = ux * self._return_home_speed
                ff_vy = uy * self._return_home_speed
            dyaw = wrap_to_pi(self._home_yaw - self._target_yaw)
            ystep = self._return_home_yaw_rate * dt
            if abs(dyaw) <= ystep:
                self._target_yaw = self._home_yaw
            else:
                sign = math.copysign(1.0, dyaw)
                self._target_yaw = wrap_to_pi(self._target_yaw + sign * ystep)
                self._target_yaw_rate = sign * self._return_home_yaw_rate
            target_home = (self._target_x == hx and self._target_y == hy
                           and self._target_yaw == self._home_yaw)
            # Previous: x/y distance only, no hold time
            # err = math.hypot(self._ekf_pos[0] - hx, self._ekf_pos[1] - hy)
            # if target_home and err <= self._return_home_tol:
            #     self._return_home_step = 'arrived'
            #     self.get_logger().info(
            #         f"RETURN_HOME: home reached ({err:.3f} m) -> holding there")
            # same rule as DOCKED: x, y (AUV axes), z, roll, pitch, yaw inside
            # their tolerances for return_home_hold_time (grace time)
            if target_home:
                self._check_home_reached(now_s)

        # x/y pull toward the (ramped) target, see docstring.
        # Previous: own P law capped at return_home_speed, no current term
        # vx = ff_vx + self._return_home_xy_gain * (self._target_x - self._ekf_pos[0])
        # vy = ff_vy + self._return_home_xy_gain * (self._target_y - self._ekf_pos[1])
        # speed = math.hypot(vx, vy)
        # if speed > self._return_home_speed > 0.0:
        #     vx *= self._return_home_speed / speed
        #     vy *= self._return_home_speed / speed
        # self._target_vx = vx
        # self._target_vy = vy
        # u/v from the shared x/y law (_on_publish_timer), plus the moving
        # target's own speed
        self._return_home_ff = np.array([ff_vx, ff_vy])
        self._target_vx = ff_vx
        self._target_vy = ff_vy

    # ------------------------------------------------------------------ output

    def _publish_desired(self) -> None:
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._odom_frame
        msg.child_frame_id = self._base_frame
        msg.pose.pose.position.x = self._target_x
        msg.pose.pose.position.y = self._target_y
        msg.pose.pose.position.z = self._target_z
        # Previous: hardcoded roll/pitch=0. Generalized to the full 6-DOF
        # target fields, though roll/pitch/vx/vy/roll_rate/pitch_rate stay
        # at their 0.0 default throughout phase 1 -- nothing moves them.
        # qx, qy, qz, qw = quaternion_from_rpy(0.0, 0.0, self._target_yaw)
        qx, qy, qz, qw = quaternion_from_rpy(
            self._target_roll, self._target_pitch, self._target_yaw)
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        # Feedforward desired twist for this phase (odom-consistent: linear
        # in odom frame, angular as roll/pitch/yaw rates) -- zero except
        # while actively ramping the target.
        # Previous: only z/yaw ever moved (phase 1/HOLD only).
        # msg.twist.twist.linear.z = self._target_vz
        # msg.twist.twist.angular.z = self._target_yaw_rate
        msg.twist.twist.linear.x = self._target_vx
        msg.twist.twist.linear.y = self._target_vy
        msg.twist.twist.linear.z = self._target_vz
        msg.twist.twist.angular.x = self._target_roll_rate
        msg.twist.twist.angular.y = self._target_pitch_rate
        msg.twist.twist.angular.z = self._target_yaw_rate
        self._desired_pub.publish(msg)

    def _publish_actual(self) -> None:
        if self._ekf_pos is None or self._ekf_quat is None:
            return
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._odom_frame
        msg.child_frame_id = self._base_frame
        msg.pose.pose.position.x = self._ekf_pos[0]
        msg.pose.pose.position.y = self._ekf_pos[1]
        msg.pose.pose.position.z = self._ekf_pos[2]
        msg.pose.pose.orientation.x = self._ekf_quat[0]
        msg.pose.pose.orientation.y = self._ekf_quat[1]
        msg.pose.pose.orientation.z = self._ekf_quat[2]
        msg.pose.pose.orientation.w = self._ekf_quat[3]

        # Previous: odom-consistent twist (odom-frame linear + Euler rates),
        # matching the old control-side tracking law. Replaced -- the RBF
        # input and the new Z1/z2 law both want raw body twist now.
        # if self._ekf_linear_body is not None and self._ekf_angular_body is not None:
        #     linear_odom, euler_rates = body_twist_to_odom_consistent(
        #         self._ekf_quat, self._ekf_linear_body, self._ekf_angular_body,
        #     )
        #     msg.twist.twist.linear.x = linear_odom[0]
        #     msg.twist.twist.linear.y = linear_odom[1]
        #     msg.twist.twist.linear.z = linear_odom[2]
        #     msg.twist.twist.angular.x = euler_rates[0]
        #     msg.twist.twist.angular.y = euler_rates[1]
        #     msg.twist.twist.angular.z = euler_rates[2]
        if self._ekf_linear_body is not None and self._ekf_angular_body is not None:
            msg.twist.twist.linear.x = self._ekf_linear_body[0]
            msg.twist.twist.linear.y = self._ekf_linear_body[1]
            msg.twist.twist.linear.z = self._ekf_linear_body[2]
            msg.twist.twist.angular.x = self._ekf_angular_body[0]
            msg.twist.twist.angular.y = self._ekf_angular_body[1]
            msg.twist.twist.angular.z = self._ekf_angular_body[2]
        self._actual_pub.publish(msg)

    def _compute_and_publish_tracking_(
        self,
        desired_pos: tuple[float, float, float],
        desired_rpy: tuple[float, float, float],
        desired_pos_dot: tuple[float, float, float],
        desired_rpy_dot: tuple[float, float, float],
        pid_xy_vel_odom: Optional[tuple[float, float]] = None,
    ) -> None:
        """Backstepping tracking-error law: computed here (mission), not in
        race_docking_control, which now only ever sees Z1/z2 -- already
        expressed in body-frame units, so it needs no frame-transform work
        of its own beyond the final tau->thruster allocation.

        z1 = actual_pose(odom) - desired_pose(odom)
        beta = J^-1 * (-H1*z1 - desired_pose_dot)
        z2 = actual_body_twist - beta
        Z1 = J^-1 * z1

        J^-1 = block_diag(R^T, T_theta^-1): R^T for the (orthogonal)
        rotation block, T_theta's true inverse (NOT transpose -- T_theta
        isn't orthogonal) for the Euler-rate block.
        """
        if (self._ekf_pos is None or self._ekf_quat is None
                or self._ekf_linear_body is None or self._ekf_angular_body is None):
            return

        roll, pitch, _yaw = rpy_from_quaternion(*self._ekf_quat)
        r = rotation_matrix_from_quaternion(*self._ekf_quat)
        t_inv = invert_euler_rate_transform(roll, pitch)

        z1_pos = np.asarray(self._ekf_pos, dtype=float) - np.asarray(desired_pos, dtype=float)
        q_desired = quaternion_from_rpy(*desired_rpy)
        z1_ang = np.asarray(quaternion_error(q_desired, self._ekf_quat), dtype=float)

        self._publish_orientation_error_deg(z1_ang)

        beta_pos = r.T @ (-self._h1_pos * z1_pos - np.asarray(desired_pos_dot, dtype=float))
        beta_ang = t_inv @ (-self._h1_ang * z1_ang - np.asarray(desired_rpy_dot, dtype=float))

        z2_pos = np.asarray(self._ekf_linear_body, dtype=float) - beta_pos
        z2_ang = np.asarray(self._ekf_angular_body, dtype=float) - beta_ang

        Z1_pos = r.T @ z1_pos
        Z1_ang = t_inv @ z1_ang

        z1_msg = Float64MultiArray()
        z1_msg.data = [float(v) for v in (*Z1_pos, *Z1_ang)]
        self._z1_pub.publish(z1_msg)

        z2_msg = Float64MultiArray()
        z2_msg.data = [float(v) for v in (*z2_pos, *z2_ang)]
        self._z2_pub.publish(z2_msg)

        # PID-guidance path -- desired_pos/desired_rpy are
        # already base_link's own target here; the twist goes through J^-1
        # at the current attitude: R^T for the odom-frame linear velocity,
        # T_theta^-1 for the Euler-angle rates.
        # Previous: only u/v were sent.
        # desired_vel_body_xy = (r.T @ np.asarray(desired_pos_dot, dtype=float))[0:2]
        # self._publish_direct_control_setpoint(desired_pos, desired_rpy, desired_vel_body_xy)
        # Previous: replaced below (PID-only x/y hold velocity)
        # lin_vel_body = r.T @ np.asarray(desired_pos_dot, dtype=float)
        # the PID path's x/y velocity can come from the x/y
        # hold (see _xy_hold_velocity()); the RBF Z1/z2 above are unchanged.
        pid_pos_dot = np.array(desired_pos_dot, dtype=float)
        if pid_xy_vel_odom is not None:
            pid_pos_dot[0:2] = pid_xy_vel_odom
        lin_vel_body = r.T @ pid_pos_dot
        ang_vel_body = t_inv @ np.asarray(desired_rpy_dot, dtype=float)
        self._publish_direct_control_setpoint(desired_pos, desired_rpy, lin_vel_body, ang_vel_body)

    def _publish_state(self) -> None:
        msg = String()
        msg.data = self._phase.value
        self._state_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SearchMissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
