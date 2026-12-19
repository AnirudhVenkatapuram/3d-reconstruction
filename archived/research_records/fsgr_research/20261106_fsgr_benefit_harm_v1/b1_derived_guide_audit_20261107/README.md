# B1 derived guide alias audit candidate

This CPU-only audit enumerates original input-manifest entries by canonical
parent directory (not literal `/scratch` versus `/sfs/weka` spelling), requires
85 t02 and 255 t04 guides, compares their names to the recorded original
attention training-image identities, and hashes every guide against the old
manifest. It preserves per-file paths, expected and actual digests, source
manifest digests and Slurm job ID; it refuses to overwrite its output.

Run on the master-verified CPU partition with the native Python executable,
after inspecting source and scheduler. This script does not submit a job and
does not create a release lock. A PASS verifies identities and bytes only; it
does not establish teacher weight identity at old cache extraction, correctness
of live matched-GT loss, actual training batches, target exclusion in the new
trainer, map correspondence after transforms, or scientific effects. Existing
zero-coverage audit and recovery history remain unchanged.
