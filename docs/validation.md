# Validation policy

MoteGPT separates three questions: does a method compute the intended result, does it reduce real resource use, and does it improve a language model? Passing any one of these is not evidence for the other two.

## Release gates

1. **Correctness.** Exact or tolerance-bounded comparison against a reference implementation; finite outputs, gradients and optimizer state where applicable; causal masking and state isolation.
2. **Reproducibility.** Fixed configuration, seed and dependency versions; disjoint training and evaluation inputs; explicit accounting of repeated token exposures versus unique data. Report what cannot be reproduced without omitted data or weights.
3. **Resource measurement.** Compare matched workloads on the same hardware and precision. Separate persistent weight bytes, runtime memory, training throughput, time to first token and decode rate. An isolated kernel speedup is not an end-to-end speedup.
4. **Quality.** Use independent held-out prompts, retention checks and paired comparisons against the same base. Reject an experimental adapter if it damages retained abilities or fails its predeclared quality threshold.
5. **Deployment.** Verify a complete save/resume lifecycle and inference on the actual candidate, including cache semantics and stop behavior. Publish model-level performance only after measuring that model.

Keep official benchmark test inputs out of training and curriculum generation. Do not mix partial benchmark runs, changed prompts, changed checkpoints or changed generation settings in one submission. Use a distinct run identity and report exact model/tokenizer/checkpoint revisions.

## Scope

The source repositories contain architecture and engineering code. Original model weights, training datasets, private benchmark data, local checkpoints, and machine-specific configurations are intentionally not distributed. Some archived research fixtures require separately acquired data or a pinned environment; a source snapshot is not the same as a fully reproducible binary release. Each module states the scope of its checked behavior.
