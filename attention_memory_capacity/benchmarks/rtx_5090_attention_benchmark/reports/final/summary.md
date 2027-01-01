# RTX 5090 attention benchmark

Seed 0, float32 eager PyTorch CUDA, one trajectory at a time.
Input source: copied_pilot_stream_and_regenerated_weights.
Matched ratios use the Mac and CUDA active seconds through the same successful write.
Active seconds sum the pilot's write timers through training and recall evaluation. Phase wall time also includes scheduling and durable checkpoints.

Pairing verification failed at widths 4, 16, 128. See the expected and observed hashes in the pairing record. Timings at those widths are unpaired.

- Primary phase took 35.881 s wall time with 0/5 cases matched. Aggregate active speedup was unavailable.
- Widths phase took 84.880 s wall time with 0/10 cases matched. Aggregate active speedup was unavailable.
- The supplied Mac baseline contains active timings. Mac phase wall time is unavailable.

| Width | Attention | Mac write | Mac updates | CUDA updates at Mac write | Mac active s | CUDA active s at Mac write | Speedup | CUDA observed writes | Status | Pending updates |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 16 | softmax | 512 | 12423 | 12549 | 77.490 | 6.406 | — | 512 | horizon | — |
| 16 | linear | 512 | 3417 | 3428 | 256.194 | 2.044 | — | 512 | horizon | — |
| 16 | sigmoid | 512 | 4557 | 4547 | 18.033 | 2.612 | — | 512 | horizon | — |
| 16 | normalized_sigmoid | 512 | 32936 | 32804 | 141.122 | 18.062 | — | 512 | horizon | — |
| 16 | leaky_relu | 512 | 4136 | 4178 | 11.350 | 2.438 | — | 512 | horizon | — |
| 4 | softmax | 512 | 16636 | 16597 | 99.316 | 8.593 | — | 512 | horizon | — |
| 4 | linear | 512 | 5335 | 5319 | 60.224 | 2.906 | — | 512 | horizon | — |
| 4 | sigmoid | 512 | 5665 | 5618 | 29.395 | 3.105 | — | 512 | horizon | — |
| 4 | normalized_sigmoid | 384 | 38125 | 37009 | 146.298 | 19.993 | — | 512 | horizon | — |
| 4 | leaky_relu | 512 | 5785 | 6080 | 18.908 | 3.338 | — | 512 | horizon | — |
| 128 | softmax | 512 | 11778 | 11789 | 75.784 | 6.221 | — | 512 | horizon | — |
| 128 | linear | 512 | 2712 | 2727 | 89.001 | 1.717 | — | 512 | horizon | — |
| 128 | sigmoid | 512 | 4088 | 4097 | 31.836 | 2.391 | — | 512 | horizon | — |
| 128 | normalized_sigmoid | 512 | 28514 | 29379 | 139.533 | 16.230 | — | 512 | horizon | — |
| 128 | leaky_relu | 512 | 3416 | 3441 | 11.749 | 2.082 | — | 512 | horizon | — |

## Sweep estimate

No paired 512-write timing is available for a progressing-sweep projection.

The time to finish all 210 trajectories remains open. The prior 5.8× ReLU pending-update result measures throughput while a write is unresolved. It supplies no completion time for ReLU or Normalized ReLU.
