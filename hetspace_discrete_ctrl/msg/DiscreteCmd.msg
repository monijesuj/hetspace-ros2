# Discrete navigation command for the HetSpace controller.
# action: one of the constants below.
# override_param: <= 0 -> use the default from action_params.yaml.
#                 > 0  -> distance (m) for MOVE actions, angle (rad) for TURN actions.
#                 Ignored for STOP / STAND_*.

uint8 action
float32 override_param

uint8 STOP             = 0
uint8 MOVE_FORWARD     = 1
uint8 MOVE_BACKWARD    = 2
uint8 TURN_LEFT_SMALL  = 3
uint8 TURN_RIGHT_SMALL = 4
uint8 TURN_LEFT_LARGE  = 5
uint8 TURN_RIGHT_LARGE = 6
uint8 STAND_UP         = 7
uint8 STAND_DOWN       = 8