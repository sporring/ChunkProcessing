# Streaming verification

Test host ownership with generated planes and a checking sink. Scheduling stays outside the library. Hold shape, support, concurrency and queue capacity fixed while increasing depth by orders of magnitude. Never retain all inputs, outputs or an output-sized oracle.

1. Exercise the managed UInt16 convolution overload with real independently pooled StackProcessing chunks, a radius-one sliding Z window and one producer. Retain at most three inputs. Keep a queue of two outputs, one writer and one in-progress output. Block a slow writer until the queue fills, then verify every delivered sample, order, metadata and completion. Track live active bytes and actual rental capacities separately. At most seven owners may be live. Only a drained successful run may be marked complete.
2. Cancel while the writer holds an output and the producer faces a full queue. Wake blocked work, join workers and release every owner including queued results. Require zero final live bytes and balanced pool counters on completion and cancellation. Detect stalled tests with a timeout. No wall-clock speed assertions.
3. Slide Python maximum over independent planes in groups of B, with one clipped halo plane on either side. Keep at most B + 2 inputs and one reusable B-plane output, including a partial tail. Verify borrowed addresses, sample values and a depth-independent peak. Compare dense batching and plane calls separately from correctness tests.

These bounds concern live owners. Report idle pool retention, process RSS and managed allocations separately where measured. A generated stream demonstrates bounded buffering in the tested hosts. File formats, independent schedulers and beyond-RAM deployment require separate qualification.
