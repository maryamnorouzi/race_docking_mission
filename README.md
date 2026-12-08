# race_docking_mission

Autonomous search-and-docking mission for the RACE AUV (ROS 2 Jazzy).

The node finds the docking station, approaches it and docks, then holds at
the dock. The station pose comes from the factor graph
(`race_auv_factorgraph`, gtsam) or directly from the AprilTag detections.

The mission feeds two controllers (see [Control paths](#control-paths)):

- **PID:** setpoints to mvp_helm's `bhv_direct_control`, then mvp_control in
  teleop mode (z, roll, pitch, yaw as positions; u, v as speeds).
- **RBF NN:** tracking errors `Z1`/`z2` to the adaptive backstepping + RBF
  neural-network controller (`docking_control_node` in
  `race_docking_control`).

Both are published every tick. Which one drives the vehicle depends on which
controller is running. The state machine and the targets are the same for
both.

## Running

```bash
ros2 launch race_docking_mission search_mission.launch.py
# other parameters:
ros2 launch race_docking_mission search_mission.launch.py params_file:=/path/to/params.yaml
```

Needs: the vehicle (or Stonefish) bringup, the controller (mvp_helm +
mvp_control, or `race_docking_control`) and, for
`dock_pose_source: factorgraph`, `race_auv_factorgraph`. All parameters are in
`config/search_mission.yaml`, each with a short comment.

## States

```
SEARCH_DESCEND <-> SEARCH_TURN --(station found)--> HOLD
      --> (PRE_APPROACH_DESCEND, optional) --> DOCK_APPROACH --> DOCKING --> DOCKED

DOCK_APPROACH / DOCKING --(station lost)--> SEARCH_WHILE_APPROACHING
SEARCH_WHILE_APPROACHING --(found)--> HOLD,  --(nothing)--> RETURN_HOME
any state --(kill topic, timeouts, depth limit, no odometry)--> KILL
SEARCH_TURN (last leg, nothing found) --> KILL
any state (except KILL) --(return_home topic)--> RETURN_HOME
KILL / RETURN_HOME (arrived) --(resume_search topic)--> SEARCH_DESCEND
```

| State | What it does | Target |
|---|---|---|
| `SEARCH_DESCEND` | Sinks to the next search depth. | x/y held where the leg started; z moves down at `search_descend_speed`; yaw held. |
| `SEARCH_TURN` | Turns 360 deg in place, slower while the factor graph is `CANDIDATE` or a tag is in view. | x/y/z held; yaw turns at `search_turn_rate_deg_s`. |
| `HOLD` | Station found. Waits `hold_approach_delay`, then starts the approach. | x/y/z held where the AUV is; yaw at the first detection. |
| `PRE_APPROACH_DESCEND` | Optional (`pre_approach_enabled`): straight down to `pre_approach_target_depth`. | x/y held; z to the target depth. |
| `DOCK_APPROACH` | Goes to the hover point above the dock: z first, then x/y. | Station dock point + `dock_approach_hover_offset_z` up, station attitude. |
| `DOCKING` | Lines up just above the dock, then goes down and presses. | Dock point + `docking_lineup_height`, then dock point - `docking_z_extra_depth`. |
| `DOCKED` | Docked; publishes `docking_accomplished` = true and keeps holding. | Same as `DOCKING`. |
| `SEARCH_WHILE_APPROACHING` | Station lost during the approach: search around where it was lost. | See below. |
| `RETURN_HOME` | Rises to the start depth, goes back to the start x/y and yaw, holds there. | Start pose, roll/pitch 0. |
| `KILL` | Safety stop: mvp_control disabled (zero thrust), helm `kill` state. | none |

### Search

A staircase from the start depth: the first leg goes
`search_first_descend_limit` down, every next leg `search_descend_step`
deeper, down to `search_max_depth` below the start. Each leg ends with a
360 deg turn. Nothing found at the last leg: `KILL`.

**Station found** (`hold_trigger`):
- `factorgraph`: the factor graph reaches `TRACKING`.
- `apriltag`: `tag_debounce_count` tag detections in a row.

**Viewpoint probe.** The factor graph needs the camera to move, not only
rotate, before it accepts the station pose. If it stays `CANDIDATE` while a
tag is in view, the turn stops and the AUV moves up and down
(`candidate_probe_z_amplitude`, `candidate_probe_z_speed`) for up to
`candidate_probe_max_time`. Still `CANDIDATE`: it steps
`candidate_step_distance` forward toward the tags and probes again, at most
`candidate_max_steps` times per leg, and not closer than
`candidate_min_tag_range` to the tags.

### Approach and docking

- **`DOCK_APPROACH`**: z goes first to `dock_approach_hover_offset_z` above
  the station dock point, then x/y.
- **Switch to `DOCKING`**: x/y each within `auto_docking_xy_tol`, z within
  `auto_docking_z_tol`, yaw within `auto_docking_yaw_tol_deg` and
  roll/pitch within `auto_docking_rp_tol_deg`, continuously for
  `auto_docking_hold_time`.
- **`DOCKING`**:
  1. Moves x/y over the dock point at `docking_lineup_height` above it.
  2. Once x/y are within `docking_near_tol`, the setpoint is frozen on the
     dock point.
  3. Once x/y are within `docking_press_xy_tol` and z is at the line-up
     height, it goes down and presses `docking_z_extra_depth` below the
     dock point.
- **`DOCKED`**: x/y within `docked_pos_tol`, z within `docked_z_tol`, yaw
  within `docked_yaw_tol_deg` and roll/pitch within `docked_rp_tol_deg`,
  continuously for `docked_hold_time`. Short moments outside (up to
  `docked_grace_time`) don't restart the count.

**Stuck recovery (`DOCKING`).** Stuck = for `docking_stuck_time` the z error
stays above `docking_stuck_z_err` without shrinking by
`docking_stuck_progress`, or roll/pitch error stays above
`docking_stuck_tilt_deg` (e.g. sitting on the tags).
1. **Get free:** moves `docking_unstick_distance` back, then forward along
   its heading, at the same z target.
2. **Free when:** the z error drops by `docking_unstick_free_drop` and the
   tilt is back under the limit.
3. **Find the tags:** descends at `docking_unstick_descent_speed` until a
   tag is seen, holds `docking_unstick_settle`, re-centers x/y and continues
   docking.
4. **Gives up:** not free after `docking_unstick_cycles` back/forward
   cycles: `RETURN_HOME`.

### Search while approaching

**Trigger:**
- `factorgraph`: the factor graph leaves `TRACKING` during `DOCK_APPROACH`
  or `DOCKING`.
- `apriltag`: no tag for `dock_approach_tag_lost_timeout` in
  `DOCK_APPROACH`.

**Search:** from where it was lost, it turns, then searches in steps of
`search_while_approaching_descend_step` with a turn each: down to
`search_while_approaching_max_depth_delta` below the entry depth, back to
the entry depth, then the same distance above it.

**Result:**
- Station found again: `HOLD` (apriltag: `DOCK_APPROACH`).
- Nothing found: `RETURN_HOME`.

### Return home

Started by the `return_home` topic. **Home reached** = x/y within
`return_home_tol`, z within `return_home_z_tol`, yaw within
`return_home_yaw_tol_deg` and roll/pitch within `return_home_rp_tol_deg`,
for `return_home_hold_time`. It then publishes `returned_home` = true and
keeps holding. `resume_search` starts the mission again from there.

## Control paths

Both paths use the same state machine and the same targets (the "Target"
column above). Each path builds its own guidance from them.

### PID path (mvp_helm + mvp_control)

The node publishes `mvp_msgs/ControlProcess` setpoints for the frame
mvp_control controls (`control_child_frame`, `race_auv/cg_link`) in
`odom_frame`; mvp_helm converts them to its world frame. mvp_control
(teleop mode) controls z, roll, pitch, yaw as positions and u, v as speeds.
The same rules apply in every state; only the target changes.

- **Search states, HOLD, PRE_APPROACH_DESCEND, SEARCH_WHILE_APPROACHING,
  RETURN_HOME:** z/roll/pitch/yaw setpoint = the state's target for
  base_link, moved to the control frame.
- **DOCK_APPROACH / DOCKING:**
  - The target is the station dock point (hover point in `DOCK_APPROACH`)
    for the AUV's own dock point (`auv_dock_point`), moved to the control
    frame.
  - z and roll/pitch/yaw are sent as one constant setpoint per state
    (`dock_fixed_z`, `dock_approach_fixed_rpy`, `docking_fixed_rpy`).
  - In `DOCKING` z is shifted by the line-up height, then by the press
    depth.
- **x/y speed:**
  - Desired speed = position error / divisor (`xy_divisor`, or the
    approach/docking divisors), clipped at `xy_max_speed`.
  - Plus a current term: `dock_current_k` times the difference between
    desired and measured speed, accumulated over time and capped at
    `dock_current_max`. It is carried across states, and it doesn't build
    up while the speed is clipped or in `KILL`.
  - The speed is rotated from `odom_frame` into the body frame (u, v) and
    moved from base_link to the control frame.
- **Attitude:** roll/pitch/yaw setpoints change at most `rpy_rate_max_deg_s`.
  The limit restarts from the measured attitude when a new state group
  starts.
- **Integrals:** mvp_control restarts its integral whenever a setpoint
  changes, so the mission adds its own on z, roll, pitch and yaw
  (`dock_*_ki`, capped by `dock_*_i_max*`).
  - Carried across states; reset only at the mission start and on
    `resume_search`.
  - Each axis pauses while its own target moves faster than
    `int_pause_z_rate` / `int_pause_rpy_rate_deg_s`.
  - The z integral only works within `dock_z_i_zone` of the target.
- **Start of a state:** x/y (and z in `HOLD`) are held where the AUV is when
  the state starts.

### RBF NN path (race_docking_control)

The mission computes the backstepping tracking errors and publishes them as
`Z1` and `z2` (`std_msgs/Float64MultiArray`, 6 values: x, y, z, roll, pitch,
yaw, in body units). `docking_control_node` does the RBF NN adaptive control
and the thruster allocation; it needs no frame transforms of its own.

Common terms:
- **η:** pose; **η_d:** target pose.
- **v:** body twist (odometry).
- **J⁻¹:** `block_diag(Rᵀ, T_θ⁻¹)`, at the current attitude. R is the
  rotation body to `odom_frame`; T_θ is the Euler-rate transform, and its
  true inverse is used (T_θ is not orthogonal).
- **H1:** `h1_diag` (6 gains).
- **Orientation error:** the quaternion error, not the Euler difference.

Each tick:

```
Z1 = J⁻¹ · z1
β  = J⁻¹ · (−H1·z1 + d)
z2 = v − β
```

What `z1` and `d` are depends on the state:

- **Search states, HOLD, PRE_APPROACH_DESCEND, SEARCH_WHILE_APPROACHING,
  RETURN_HOME** (base_link):
  - `z1 = η − η_d`, where η_d is the state's target.
  - `d = −η̇_d`, the state's own target rate: `search_descend_speed` while
    descending, `search_turn_rate_deg_s` while turning, 0 when holding.
- **DOCK_APPROACH / DOCKING** (the AUV dock point against the station dock
  point, or the hover point in `DOCK_APPROACH`), with `e = η − η_d`:
  - `z1 = e / z1_divisor`
  - `d = e / velocity_divisor`
  - **Divisors:**
    - `DOCK_APPROACH`: `dock_z1_divisor` / `dock_velocity_divisor`, with z
      using `dock_approach_z1_z_divisor` / `dock_approach_velocity_z_divisor`.
    - `DOCKING`: `docking_z1_divisor` / `docking_velocity_divisor`.

Shared with the PID path:
- the state machine and every target;
- the depth limits on the search/HOLD targets;
- the x/y moves of the stuck recovery.

PID path only:
- the x/y speed clip and current term;
- the rpy rate limit and the mission-side integrals;
- the `DOCKING` line-up height and press (the RBF target is the dock point
  itself);
- the constant `DOCKING` setpoint.

## Safety

- **Depth limits** on every setpoint:
  - Surface: never shallower than the start depth or `min_depth`.
  - Bottom: never deeper than `max_depth_from_start`. Outside the dock
    states, also never closer than `min_altitude` to the bottom, from the
    DVL altitude (`altitude_topic`). With no altitude for
    `altitude_timeout`, only `max_depth_from_start` applies.
- **`KILL` when:**
  - the actual depth goes more than `max_depth_kill_margin` past the depth
    limit;
  - no odometry arrives for `ekf_stale_timeout`;
  - not docked within `docking_timeout`;
  - the mission runs longer than `mission_timeout`;
  - the search ends with nothing found;
  - the `kill` topic is received.

## ROS interface

Topics are relative to the node namespace (`race_auv` in the launch file).

**Inputs**

| Topic (parameter) | Type | Use |
|---|---|---|
| `ekf_odom_topic` | `nav_msgs/Odometry` | AUV pose and speed (factor graph odometry by default). |
| `factorgraph_dock_state_topic` | `race_auv_msgs/DockState` | Station pose and state (`NO_STATION`, `CANDIDATE`, `TRACKING`). |
| `dock_pose_topic` | `geometry_msgs/PoseStamped` | Raw AprilTag dock pose: tag seen/lost, and the station pose in `apriltag` mode. |
| `altitude_topic` | `geometry_msgs/PointStamped` | DVL altitude (`point.z` = -altitude). |
| `start_approach`, `start_docking`, `abort_docking`, `return_home`, `resume_search`, `kill` | `std_msgs/Empty` | Manual commands. |
| TF `base_link -> auv_dock_point`, `base_link -> cg_link` | | Read once and cached. |

**Outputs**

| Topic | Type | Use |
|---|---|---|
| `direct_control_setpoint_topic` | `mvp_msgs/ControlProcess` | PID path: setpoints to mvp_helm `bhv_direct_control`. |
| `Z1`, `z2` | `std_msgs/Float64MultiArray` | RBF NN path: tracking errors to `docking_control_node`. |
| `mission_state` | `std_msgs/String` (latched) | Current state. |
| `docking_accomplished` | `std_msgs/Bool` (latched) | True in `DOCKED`. |
| `returned_home` | `std_msgs/Bool` (latched) | True once home is reached in `RETURN_HOME`. |
| `desired_odometry`, `actual_odometry`, `raw_diff`, `orientation_error_deg`, `tag_relative_pose`, `dock_point_odom`, `dock_point_odom_fg` | | Monitoring. |

**Services used:** `helm_change_state_service` (helm `docking` / `kill`
state), `controller_enable_service` (mvp_control on/off for `KILL`).

## Structure

- `race_docking_mission/search_mission_node.py`: the mission node.
- `race_docking_mission/geometry_utils.py`: rotations, quaternion/RPY
  helpers, Euler-rate transforms (tested in `test/test_geometry_utils.py`).
- `race_docking_mission/frames.py`: pose composition and inversion.
- `race_docking_mission/quintic.py`: quintic segment math (tested in
  `test/test_quintic.py`).
- `config/search_mission.yaml`: all parameters.
- `launch/search_mission.launch.py`: starts the node in the `race_auv`
  namespace.
