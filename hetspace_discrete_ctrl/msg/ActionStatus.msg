# Status feedback published by discrete_action_node after each command.
# An agent / test harness should wait for SUCCESS or FAILED before sending
# the next command.

uint8 status
uint8 last_action     # echo of DiscreteCmd.action this status refers to
string message        # human-readable detail (empty on success)

uint8 IDLE      = 0
uint8 EXECUTING = 1
uint8 SUCCESS   = 2
uint8 FAILED    = 3