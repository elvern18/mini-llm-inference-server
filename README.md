# mini-llm-inference-server

A small LLM inference server written in NumPy, to see how engines like vLLM actually serve requests. It has a KV cache, a paged block allocator, continuous batching with a priority queue, and token streaming, in about 1,400 lines that run on a laptop CPU.

![The server loop: requests wait in a queue, get admitted when their KV blocks fit, and then decode, sample, stream and retire on every step](docs/img/fig1-overview.svg)

*Figure 1. The server loop. On every decode step it admits waiting requests whose prompt fits in free KV blocks, generates one token for each running request, streams it, and retires the requests that are done. The block pool at the bottom is the real state during step 5 of the demo, just before the requests retire: dark blue blocks belong to one request, light ones to the other three, white ones are free.*

## What this is, and what it isn't

I built this by working through Deep-ML's [Build a Mini LLM Inference Server](https://www.deep-ml.com/projects/build-a-mini-llm-inference-server) project: 51 steps, each one a function, going from a numerically stable softmax up to a benchmark harness. Deep-ML collects the answers into one long file. This repo is the same code split into eight files by topic, with tests and a write-up of how the pieces fit.

It's sized for learning, not for serving anything real. Some things to know before reading the code:

| In this repo | In a real engine (vLLM, SGLang) |
| --- | --- |
| One layer, one attention head, no MLP or layer norm | Dozens of layers, each with attention and an MLP |
| No positional encoding, so "xab" and "axb" give the same next-token logits | Rotary position embeddings (RoPE) |
| Random weights, so the generated text is gibberish | Trained weights |
| 31 tokens, one per character | 32k to 150k subword tokens |
| A batch is a Python loop over sequences | One batched forward pass on the GPU |
| The server is an in-process loop, and chunks are plain dicts | An HTTP server streaming server-sent events |
| NumPy on the CPU, with torch only inside the softmax | PyTorch plus custom GPU kernels |
| The benchmark counts time in decode steps | Wall-clock seconds |

None of that changes how the serving parts work, which is the point. The code also has a few rough edges of its own, listed under [Known quirks](#known-quirks), each with a test.

## Running it

You need Python 3.10 or newer. Torch is only used inside `stable_softmax`, so the CPU build is enough: about 850 MB installed, against about 5 GB for the default CUDA build.

```bash
git clone https://github.com/elvern18/mini-llm-inference-server.git
cd mini-llm-inference-server
python -m venv .venv
source .venv/bin/activate
pip install numpy
pip install torch --index-url https://download.pytorch.org/whl/cpu
python demo.py
```

It takes about a second and prints:

```text
[sampling] greedy=4, sampled=4, probs=[0.22270014 0.         0.         0.         0.77729986]
[vocab] size=31, bos=1, eos=2
[tokenize] prompt='hello world' ids=[1, 12, 9, 16, 16, 19, 4, 27, 19, 22, 16, 8] roundtrip='hello world'
[single] generated ids=[13, 7, 12, 13, 12, 7] text='ichihc'
[allocator] blocks=32, block_size=8, usage={'used': 0, 'free': 32, 'total': 32}
[server] submitted requests: ['req-0', 'req-1', 'req-2', 'req-3']
[server] req-0: tokens=[12, 23, 12, 30, 7] text='hshzc'
[server] req-1: tokens=[5, 6, 19, 24, 6] text='abotb'
[server] req-2: tokens=[14, 16, 14, 6, 10] text='jljbf'
[server] req-3: tokens=[13, 7, 7, 6, 23] text='iccbs'
[allocator] post-run usage={'used': 0, 'free': 32, 'total': 32}
[bench] wall=0.0066s report keys=['ttft', 'itl', 'throughput', 'percentiles', 'total_time']
  ttft: {'req-0': 1.0, 'req-1': 1.0, 'req-2': 1.0}
  itl: {'req-0': 1.0, 'req-1': 1.0, 'req-2': 1.0}
  throughput: {'tokens_per_second': 3.0, 'requests_per_second': 0.6, 'total_tokens': 15, 'total_requests': 3}
  percentiles: {50.0: 1.0, 90.0: 1.0, 99.0: 1.0}
  total_time: 5.0000
```

Reading it from the top: the sampling pipeline on five made-up logits, the vocabulary, one prompt encoded and decoded, one request generated on its own, then four requests going through the server together. `post-run usage` shows that every KV block came back once they finished. The `[bench]` numbers are counted in decode steps, so `tokens_per_second: 3.0` really means three tokens per step.

To run the tests:

```bash
pip install pytest
pytest
```

You should see `17 passed, 4 xfailed`. The expected failures are the known quirks.

## How it fits together

Every request goes through the same loop (Figure 1). The server keeps two lists: requests waiting to start, ordered by priority, and requests that are running. On each decode step it:

1. admits waiting requests while the batch has room and there are enough free KV blocks for their prompt,
2. runs one decode step for every running request, reading and writing the shared block pool,
3. samples the next token for each of them,
4. sends each new token to the client as a small chunk,
5. retires the requests that hit their token budget or the end-of-sequence token, and gives their blocks back.

That's continuous batching in short: the batch is rebuilt on every step, not once per batch.

The code is split the way Deep-ML splits the project, one file per part (Figure 2). A file never imports from one drawn above it, so you can read them from the bottom up.

![The eight files and their imports](docs/img/fig2-code-map.svg)

*Figure 2. The eight files in `mini_infer/`. Arrows point at what a file imports. Imports already implied by another arrow are left out: `scheduler.py` also imports `sampling.py`, for example.*

## A request's journey

Here is one request from the demo, followed from start to finish. The numbers are real: they come from running `demo.py` and recording what the server did on each step.

![Sequence diagram of req-0 from submit to response](docs/img/fig3-journey.svg)

*Figure 3. The request "hello world" from submit to response. Each decode step is one tick. Ticks 2 to 4 look just like tick 1, so they're folded together.*

1. **Submit.** `submit_request` turns "hello world" into 12 token ids, `[1, 12, 9, 16, 16, 19, 4, 27, 19, 22, 16, 8]`: the `<bos>` token, then one id per character. It names the request `req-0` and pushes it onto the waiting queue with priority 0.
2. **Admit (tick 1).** The prompt needs `blocks_needed(12, 8) = 2` blocks of 8 slots. All 32 blocks are free and the batch has room, so it's admitted.
3. **Prefill.** The server computes K and V for all 12 prompt tokens and writes them into the paged cache. The allocator hands out blocks from the end of its free list, so `req-0` gets blocks 31 and 30.
4. **Decode (ticks 1 to 5).** On every tick, `continuous_batch_step` embeds the request's last token, writes one more K/V row, gathers all the rows back out of the blocks and runs attention over them to get the logits for the next token. At tick 5 the 17th row no longer fits in two blocks, so block 21 is added. (Without quirk 2 below it would only have needed 16 rows.)
5. **Sample.** The logits go through temperature 1.0, top-k 5 and top-p 0.9, and one token is drawn. Over the five ticks that gives `h`, `s`, `h`, `z`, `c`.
6. **Stream.** Each new token goes out as a chunk like `{'request_id': 'req-0', 'token_id': 12, 'text': 'h', 'finished': False}`. The fifth one says `'finished': True`.
7. **Retire (tick 5).** Five tokens was the budget, so the request finishes with reason `"length"`, and blocks 31, 30 and 21 go back on the free list.
8. **Respond.** `build_completion_response` returns `{'request_id': 'req-0', 'text': 'hshzc', 'output_ids': [12, 23, 12, 30, 7], 'finish_reason': 'length'}`.

The other three requests ride along on the same ticks, which is the whole reason to batch.

## The four parts that make it a server

### KV cache

A transformer generates one token at a time, and each new token attends to every token before it. The keys and values of those earlier tokens never change, so there's no need to compute them again. The KV cache keeps them.

For "hello world", producing five tokens without a cache means computing K and V for 12 rows, then 13, then 14, and so on: 70 rows in total. With the cache it's the 12 prompt rows once, then one new row per token: 16 rows (Figure 4).

![Work per token with and without a KV cache, and the cache growing](docs/img/fig4-kv-cache.svg)

*Figure 4. (a) K/V rows computed to produce each new token, with and without a cache. (b) The cache itself: prefill writes the prompt's 12 rows in one go, and each decode step adds one.*

`model_prefill` runs the whole prompt at once and fills a fresh cache. `model_decode_step` takes one token, appends its K and V, and attends over everything stored so far. The test `test_decoding_with_the_cache_matches_recomputing_from_scratch` checks the promise all of this rests on: decoding with the cache gives the same logits as recomputing everything.

Code: `mini_infer/transformer.py`, steps 10 to 16.

### Paged attention and the block allocator

A plain KV cache reserves room for the longest possible sequence, for every request, before it starts. Most of that room is never used, and it limits how many requests fit in memory at once. Paged attention, the idea behind vLLM, stores the cache in small fixed-size blocks instead, much like an operating system pages memory.

Here there is one pool of 32 blocks with 8 token slots each, shared by every request. Each request has a block table that maps its logical blocks (positions 0 to 7, 8 to 15, and so on) to whichever physical blocks were free. They don't have to be next to each other: `req-0` ends up in blocks 31, 30 and 21 (Figure 5).

![Logical blocks, the block table, and the physical pool](docs/img/fig5-paged-kv.svg)

*Figure 5. Paging in the demo at tick 5. (a) `req-0`'s 17 K/V rows fill two blocks and one slot of a third. (b) Its block table. (c) The pool shared by all four requests. Dotted blocks are free.*

The only waste left is the unused end of each request's last block, 7 slots here, so less than one block per request. The functions involved:

- `blocks_needed` rounds up to whole blocks: 12 tokens need 2 blocks, 17 need 3.
- `allocate_block` takes a block off the free list, and `free_sequence_blocks` gives all of a request's blocks back when it's done.
- `append_to_paged_cache` writes new rows and allocates a new block whenever the current one is full.
- `gather_kv_from_blocks` copies a request's rows back out in order, so the attention code can treat them as one array. Real engines skip this copy and read the blocks directly inside the attention kernel.

Code: `mini_infer/paged_kv.py`, steps 17 to 25.

### Continuous batching and scheduling

Batching lets one decode step serve many requests. The simple way, static batching, takes a group of requests and runs them until the longest one is done. Short requests finish early and their slot sits idle until the whole batch ends. Continuous batching, introduced by Orca, refills a slot on the very next step.

Figure 6 runs the same eight requests (3, 7, 2, 5, 6, 2, 4 and 3 tokens long) both ways, with room for four at a time. Static batching takes 13 steps. Continuous batching takes 9 and keeps 89% of the slots busy instead of 62%. The continuous schedule is recorded from this repo's server loop. The static one follows the rule `static_batch_generate` uses: a batch runs until its longest request is done.

![Static and continuous batching of the same eight requests](docs/img/fig6-batching.svg)

*Figure 6. The same eight requests, four slots. Static batching holds a finished request's slot until the batch is over. Continuous batching hands it to the next request on the following step.*

Scheduling decides who goes next. Waiting requests sit in a min-heap keyed on priority, so a smaller number goes first. A request is admitted when the batch has fewer than `max_running` requests (4 in the demo) and there are enough free blocks for its prompt (Figure 7).

![States of a request: waiting, running, finished, and preemption](docs/img/fig7-scheduler.svg)

*Figure 7. The states a request moves through. The dashed path is preemption: `preempt_sequence` frees a running request's blocks and puts it back in the queue, but the server loop never calls it.*

The project also builds a fuller scheduler, `schedule_step`, out of `select_admissions` and `preempt_sequence`. But `drive_until_complete` does its own simpler admission and never calls it. So if memory runs out in the middle of generating, the server raises an out-of-memory error instead of preempting someone (quirk 3).

Code: `mini_infer/scheduler.py`, steps 34 to 41, for the batch step and the scheduler; `mini_infer/sequence.py`, steps 26 to 33, for a single request and the static batch.

### Streaming

Nobody wants to wait for a whole answer before seeing the first word, so the server sends each token as soon as it exists. Each call to `drive_until_complete` returns one chunk per new token, always in the same shape:

```python
{'request_id': 'req-0', 'token_id': 12, 'text': 'h', 'finished': False}
```

![The chunks streamed for the four demo requests, tick by tick](docs/img/fig8-stream.svg)

*Figure 8. The chunks for the demo's four requests, one per tick. Each request's last chunk has `finished=True`.*

When a request is done, `collect_request_output` and `build_completion_response` return the full text and a finish reason: `"length"` if it used up its token budget, `"eos"` if it produced the end-of-sequence token. There's no network in this repo. In a real server these chunks would go out over HTTP as server-sent events.

Code: `mini_infer/server.py`, steps 42 to 46.

## The smaller pieces

### Sampling

The demo's first line runs the whole pipeline on five made-up logits (Figure 9). Dividing by a temperature of 0.8 makes the distribution sharper. Top-k keeps the k largest logits. Top-p keeps the smallest set of tokens whose probabilities add up to at least p. Softmax turns what's left into probabilities, and then the next token is either the most likely one (`greedy_select`) or a random draw (`sample_from_probs`).

![The sampling pipeline applied to five logits](docs/img/fig9-sampling.svg)

*Figure 9. The demo's sampling example, stage by stage. After top-k and top-p only tokens 0 and 4 are left, with probabilities 0.22 and 0.78.*

Code: `mini_infer/sampling.py`, steps 1 to 6.

### Tokenizer

Every character in three short sentences becomes a token, after four special ones: `<pad>`, `<bos>`, `<eos>` and `<unk>`. That's 31 tokens. Anything it hasn't seen maps to `<unk>`.

Code: `mini_infer/tokenizer.py`, steps 7 to 9.

### Benchmark

`run_throughput_latency_benchmark` submits prompts, drives the server one step at a time and timestamps every chunk. From those events it computes the time to first token (TTFT), the average gap between tokens (inter-token latency, ITL), throughput, and percentiles of the TTFT. The clock is the decode step, not wall time, so the numbers describe the schedule rather than how fast your computer is (Figure 10).

![TTFT and inter-token latency on the benchmark's step clock](docs/img/fig10-metrics.svg)

*Figure 10. The benchmark's three requests. All three start together, so the first token arrives one step after submit and every later token one step after the previous one.*

Code: `mini_infer/bench.py`, steps 47 to 51.

## Code map

```text
mini_infer/      the 51 functions, one file per part of the project
demo.py          the end-to-end demo
tests/           checks behind what this README says, plus the known quirks
docs/figures/    the script that draws the figures from real runs
docs/img/        the figures
```

Every function still has its `# Step N` comment, so it's easy to match against the Deep-ML project. The demo uses 41 of the 51 functions. The other ten are complete, but nothing in the demo calls them: `paged_attention_step`, `build_batch_step_input`, `batched_decode_step`, `static_batch_generate`, `has_free_capacity`, `run_continuous_batching`, `priority_queue_pop`, `select_admissions`, `preempt_sequence` and `schedule_step`.

<details>
<summary>All 51 steps, by file</summary>

| File | Steps | Functions |
| --- | --- | --- |
| `sampling.py` | 1-6 | `stable_softmax`, `apply_temperature`, `top_k_filter`, `top_p_filter`, `sample_from_probs`, `greedy_select` |
| `tokenizer.py` | 7-9 | `build_vocab`, `encode_prompt`, `decode_tokens` |
| `transformer.py` | 10-16 | `embed_tokens`, `linear_projection`, `init_kv_cache`, `append_kv`, `causal_attention`, `model_prefill`, `model_decode_step` |
| `paged_kv.py` | 17-25 | `blocks_needed`, `init_block_allocator`, `allocate_block`, `free_block`, `append_to_paged_cache`, `gather_kv_from_blocks`, `paged_attention_step`, `free_sequence_blocks`, `kv_blocks_in_use` |
| `sequence.py` | 26-33 | `make_request`, `init_sequence_state`, `sequence_decode_step`, `is_sequence_done`, `generate_single_sequence`, `build_batch_step_input`, `batched_decode_step`, `static_batch_generate` |
| `scheduler.py` | 34-41 | `has_free_capacity`, `continuous_batch_step`, `run_continuous_batching`, `priority_queue_push`, `priority_queue_pop`, `select_admissions`, `preempt_sequence`, `schedule_step` |
| `server.py` | 42-46 | `format_stream_chunk`, `submit_request`, `drive_until_complete`, `collect_request_output`, `build_completion_response` |
| `bench.py` | 47-51 | `time_to_first_token`, `inter_token_latency`, `aggregate_throughput`, `latency_percentiles`, `run_throughput_latency_benchmark` |

</details>

## Known quirks

The code is exactly as I wrote it for Deep-ML, so these are still in there. Each of the first four has a test in `tests/test_known_quirks.py` marked as an expected failure. If one gets fixed, pytest will flag it.

1. **Top-p is ignored in three of the four decode paths.** `sequence_decode_step`, `batched_decode_step` and `static_batch_generate` store the result of `top_p_filter` in `probs`, then overwrite it with a softmax of the unfiltered logits. The server's path, `continuous_batch_step`, gets it right.
2. **The paged path writes the last prompt token twice.** Admission stores K and V for the whole prompt, and then the first decode step feeds the last prompt token in again. Paging itself is exact (see `test_paged_attention_equals_attention_over_the_same_contiguous_rows`), but because of the extra row the server's greedy output can differ from the single-request path.
3. **Preemption is never called.** When the block pool runs out mid-generation, `allocate_block` raises `RuntimeError('OOM')` instead of the scheduler pausing a request.
4. **Equal priorities can crash the queue.** `priority_queue_push` breaks ties with `len(heap)`, which repeats once something has been popped. When two entries tie on both, `heapq` falls back to comparing the request dicts and raises a `TypeError`. The demo never hits this, because it submits everything before the first pop.
5. **The benchmark's "seconds" are decode steps.** In the demo, `tokens_per_second: 3.0` means three tokens per step. `test_benchmark_time_is_counted_in_decode_steps` pins this down.

Quirks 1 and 2 take about five lines to fix.

## Where it could go next

- Have the server loop call the scheduler, so a full pool preempts a request instead of failing.
- Run each step's batch through one matrix multiply instead of a Python loop.
- Add positions (RoPE), an MLP and more layers, then load real weights.
- Chunked prefill, and a prefix cache so shared prompt prefixes are stored once.
- An HTTP endpoint that streams the chunks as server-sent events.

## Credits

- The project and its 51 steps come from [Deep-ML](https://www.deep-ml.com/projects/build-a-mini-llm-inference-server). Each function's docstring describes its step. `git log --reverse` shows the order I solved them in.
- Paged attention: Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023. This is the paper behind vLLM.
- Continuous batching: Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), OSDI 2022.
- The figures are drawn by `docs/figures/make_figures.py` from real runs of the code. To redraw them: `pip install matplotlib`, then `python docs/figures/make_figures.py`.

## License

MIT. See [LICENSE](LICENSE).
