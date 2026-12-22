# Success contract

Task: Move the stack of three pieces from its source peg to the peg at the left-arm end of the wooden board, one piece at a time, never putting a larger piece on a smaller one. Any peg may be used in between.

The destination is D, the shortest end peg at largest world y. The initial stack is red (largest), purple, teal (smallest). All three must finish on D in that order, holes around the peg axis, resting on board/each other, released and stable for at least 20 control steps. D is shorter than the completed stack: the final teal hole must align with the peg axis, but the peg need not physically extend into that top piece. The agent must see three distinct color layers at the LEFT-END peg, other pegs empty, hands withdrawn, and no subsequent sliding in fresh wrist and overhead frames.

The simulator checks centers relative to the movable board and destination peg, bottom heights and orientation, low velocity and grippers clear for 20 steps. It permanently rejects observed larger-on-smaller support or multiple pieces being transported together. These physical approximations are imperfect, so the real episode also requires visual ledger checks after every extraction and placement. A rule violation fails immediately and cannot be erased by restoring the final stack.

An error-free script, an end-effector pose, a closed gripper, partial relocation, a piece resting on a peg tip, a final stack still held in a gripper, or a stack at the second peg A does not count.
