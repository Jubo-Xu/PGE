"""
pge_jit.drivers - wrappers that drive a clustering object round by round.

sync.py: synchronous lock-step driver (feed every round, no early reject);
equivalent to ClusteringOvergrowBatch.run on the dense reference side.
"""
