# ldpc_post_selection

Upstream: https://github.com/seokhyung-lee/ldpc-post-selection (MIT), submodule
`upstream/` pinned at 4e5989a (2026-01-30).  Paper: S.-H. Lee, L. H. English,
S. D. Bartlett, "Efficient Post-Selection for General Quantum LDPC Codes",
arXiv:2510.05795.

What it computes: one BP+LSD decode per shot (the LSD cluster stage always
runs), then a per-shot confidence metric from the clusters, the cluster size or
LLR α-norm fraction `Q ∈ [0, 1]` (lower = more confidence; accept when
`Q <= cutoff`).  No logical-operator information, one logical class, any QLDPC
code.  The package can also compute a logical-gap proxy by decoding several
logical classes; not used.

How it is wired: `experiments/lib/decoders.py` imports
`ldpc_post_selection.SoftOutputsBpLsdDecoder` from `upstream/src` (path added
by the adapter; nothing is pip-installed) and exposes it as the decoder
`bplsd_cluster`, whose soft column is `Q` with the orientation declared.
Its own submodule (`simulations/utils/SlidingWindowDecoder`) is only used by
the upstream simulation scripts and is not initialised.

Extra dependencies (pinned in `environment.yml`): joblib, python-igraph, numba.
Requires `ldpc >= 2.4.0` (always-run-LSD option); the repo pins 2.4.1.
