std_msgs/Header header

# bbox is valid (width != -1) only while status == STATUS_LOCKED or STATUS_LOST
int32 x
int32 y
int32 depth
int32 width
int32 height

# Detector track state
uint8 STATUS_SEARCHING = 0   # no track, or track lost too long: full-frame search, no bbox
uint8 STATUS_CANDIDATE = 1   # unused by the Kalman tracker (kept for older consumers)
uint8 STATUS_LOCKED    = 2   # detection matched this frame, bbox = Kalman estimate
uint8 STATUS_NO_CAMERA = 3   # no camera frame within stale_timeout_s
uint8 STATUS_LOST      = 4   # no detection for <= lost_max_misses frames, bbox = Kalman prediction

uint8 status
float32 score   # confidence of the matched detection this frame (0 when none)
