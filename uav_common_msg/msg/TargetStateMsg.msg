# Target 3D state from the detector's TargetKF3D (uav_vision_dectect), published once per camera frame.
# Frame: the interceptor's PX4 local NED (same origin as /px4_1/fmu/out/vehicle_local_position).
# header.stamp = capture time of the frame the state is predicted to (image stamp - image_latency_s).
std_msgs/Header header

# false: no 3D track (reset, not initialised, or no own pose on this frame); other fields undefined
bool valid

# true: a measurement was fused on this frame; false: prediction only (target not matched)
bool updated

float64[3] position_ned       # m
float64[3] velocity_ned       # m/s
# Singer-model acceleration (2026-11-02); zeros and has_acceleration false from a constant-velocity filter
bool has_acceleration
float64[3] acceleration_ned   # m/s^2
# 6x6 covariance of [position, velocity], row-major
float64[36] covariance

uint32 updates                # measurements fused since the 3D track (re)started
float32 time_since_update_s   # capture time of this state - capture time of the last fused measurement
float32 range_m               # |position - own position| at the stamp
