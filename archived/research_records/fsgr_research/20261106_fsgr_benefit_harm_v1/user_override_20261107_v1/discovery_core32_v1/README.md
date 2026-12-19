# Draft core discovery wave, not released

Core has 24 map-off cases (both captures, both seeds, one repeat, six arms) and
8 aligned cases (both captures, seed42, one repeat, four C arms). Secondary has
all 64 other rows from the preserved 96-row matrix; no automatic activation.
This sacrifices planned execution-repeat variance and map-on seed replication in
the core wave: no seed-reproducible map interaction or repeat variance follows
from core alone. Research phase/scientific gates still apply. Both scripts have
%2 throttle, but never run both arrays concurrently: global project GPU cap 2.
They use scratch output paths and pin historical map controls. These are draft
manifest and Slurm wrappers only; draft_worker always fails safely. Full runner,
checkpoint, true scoring wiring and source/data/correctness audit are missing.
No submission is authorized by these files, and smoke completion alone is not
scientific release. Wait for explicit written revised phase gates.
