# RTX 5090 attention benchmark

Seed 0, float32 eager PyTorch CUDA, one trajectory at a time.
Input source: copied_pilot_stream_and_regenerated_weights.
Matched ratios use the Mac and CUDA active seconds through the same successful write.
Active seconds sum the pilot's write timers through training and recall evaluation. Phase wall time also includes scheduling and durable checkpoints.

Pairing verification failed at widths 4, 16, 128. See the expected and observed hashes in the pairing record. Timings at those widths are unpaired.

- Primary phase took 35.881 s wall time with 0/5 cases matched. Aggregate active speedup was unavailable.
- The supplied Mac baseline contains active timings. Mac phase wall time is unavailable.

| Width | Attention | Mac write | Mac updates | CUDA updates at Mac write | Mac active s | CUDA active s at Mac write | Speedup | CUDA observed writes | Status | Pending updates |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 16 | softmax | 512 | 12423 | — | 77.490 | — | — | 0 | horizon | — |
| 16 | linear | 512 | 3417 | — | 256.194 | — | — | 0 | horizon | — |
| 16 | sigmoid | 512 | 4557 | — | 18.033 | — | — | 0 | horizon | — |
| 16 | normalized_sigmoid | 512 | 32936 | — | 141.122 | — | — | 0 | horizon | — |
| 16 | leaky_relu | 512 | 4136 | — | 11.350 | — | — | 0 | horizon | — |

## Sweep estimate

No paired 512-write timing is available for a progressing-sweep projection.

The time to finish all 210 trajectories remains open. The prior 5.8× ReLU pending-update result measures throughput while a write is unresolved. It supplies no completion time for ReLU or Normalized ReLU.
