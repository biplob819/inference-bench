# N1.1 tasks

1. Write the failing tests: workload determinism, schema rejection, loadgen timing against the mock (closed and open loop), error capture, results build and manifest, CLI end to end.
2. Build workload, mock server, loadgen, schema, results and CLI until they pass.
3. Run `python3 harness/node_converge.py N1.1` until it passes.
4. Hand off to the verifier; fix what it confirms.
5. Flip IB-01 green with its proofs, add the changelog entry, bump the version to 0.1.0, commit, tag `v0.1.0` locally.
