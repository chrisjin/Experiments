# Experiment 02 setup

Experiment 01 was inspected at repository revision `44641f1c2585a53818ce690c5c2aa6cc576bf887`. The copy manifest inventories the independently copied inputs and implementation. Initial source and destination SHA-256 digests matched and the copies had distinct inodes.

Excluded components include the earlier raw corpus cache, datasets other than TinyStories, prior weights and optimizer state, generated results and journals, environments, compiled caches, and Git metadata. Prior measurement values are used only for historical context and data provenance checks.

## Protocol decisions

TinyStories remains on data fingerprint `f91a9c95665a79bf2a18`. All five first-batch digests match the earlier experiment. Experiment 02 also records full ordered index hashes for the two budgets. The copied validation and test windows are retained, including 231,715 test targets and 2,048 matched context probes.

The A, B, C, H and J maps and named initialization streams were retained. Attention explicitly masks padded keys on held-out inputs. The unchanged Triton belief kernel serves all belief variants. Gate multiplication is factored through the query before entering the kernel. Scaling is applied outside the kernel to history only. The Jlin branch bypasses the final tanh. Correctness checks compare eager and fused outputs and gradients and test the required initialization identities.

The queue retries numerical failures with the original TF32 setting. It stores the failed worker traceback and queue events. The five-worker limit comes from the RTX 5090 pilot, which measured 192.8, 290.4 and 361.3 updates/s at one, two and five workers. The estimated wall time is 41 minutes, with a planning range of 31–66 minutes.

The repeated source integrity check was performed at the end of setup. Detached jobs use only Experiment 02 data and implementation. The independent temporary run used the copied TinyStories arrays, installed plotting dependencies, and the workstation's Python and CUDA runtime.
