# Success contract

Goal in task terms: hang all the mugs on the wooden mug rack, each by its handle on one of the rack's pegs, let go of them, and bring both arms back to their start pose.

There are two visible mugs. In the world, both must be supported with a rack peg crossing the interior of their handle, the inner upper handle contacting that peg, each mug clear of table/base and held by no gripper. Peg assignments must be distinct. Both grippers must be open, both arms near their recorded start joints, and both mugs must remain continuously suspended by their handles for 30 consecutive steps after release. Small swinging or rotation is allowed; the check does not demand zero velocity. A simulation result is valid only for its approximate geometry.

On hardware, use wrist/overhead oblique views to see the peg crossing each handle hole, mug bottoms suspended, no finger contact, no body wedging or table/base support. After retreat and at least 30 steps of settling, both mugs must still hang and both arm states must match saved start poses (joint error <0.08 rad, tool error <0.015 m).

The condition must hold at episode completion, not merely during a held insertion. No specified ordering or irreversible action count exists. Broken mugs or a fallen unusable rack prevent task completion; an intact reachable dropped mug can be retried after remeasurement within the budget.

Script completion, target poses, closed grippers, one hung mug, apparent 2D overlap, mug balanced on a peg by its body, or mugs supported by table/base do not count.
