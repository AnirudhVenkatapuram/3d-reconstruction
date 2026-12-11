"""External master launcher trust anchor; intentionally not a frozen spec source.

The master freezes source and spec first, then issues a B1 receipt and creates
an independently reviewed launcher authority containing its hash. The master
must pin this file and the Slurm command separately in the CPU release record.
This placeholder grants no execution.
"""
MASTER_RELEASE_RECEIPT_SHA256 = None
