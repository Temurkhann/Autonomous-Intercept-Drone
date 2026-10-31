std_msgs/Header header

# bbox is valid (width != -1) only while status == STATUS_LOCKED
int32 x
int32 y
int32 depth
int32 width
int32 height

# Detector lock state machine
uint8 STATUS_SEARCHING = 0   # running YOLO, nothing confirmed
uint8 STATUS_CANDIDATE = 1   # YOLO detection, waiting for N consecutive confirmations
uint8 STATUS_LOCKED    = 2   # target confirmed, LightTrack is following it
uint8 STATUS_NO_CAMERA = 3   # no camera frame within stale_timeout_s

uint8 status
float32 score   # YOLO confidence (SEARCHING/CANDIDATE) or tracker score (LOCKED)
