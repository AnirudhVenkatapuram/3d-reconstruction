# Initial B3 driver fixture import failure

The first local synthetic test attempt failed in both aligned/shifted CS cases:
Python resolved the generic name `resource_guard` from the B2 teacher-binding
directory rather than the separate B3 map-on guard, which correctly rejected
the B3 task ID. This was a CPU test/import error, not a GPU or scientific run.

The fixture was changed to import the B3 guard by explicit file location and
the rerun passed. Preserve this failure: the candidate driver currently accepts
injected dependencies, and a production runtime needs independent exact-path,
hash and module-resolution checks before it can be released. The later passing
fixture does not establish that the actual launcher will import correct code.
