# Superseded by v2

Audit 21570756 failed because the camera intrinsics tensor was on the CPU. No adaptation models ran. All dependent jobs and the expansion controller were cancelled. The fix transfers intrinsics to the geometry device. Continue in ../20261019_bounded_pilot_v2.
