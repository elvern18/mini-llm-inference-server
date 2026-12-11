# mini-llm-inference-server

A small LLM inference server written in NumPy, to see how engines like vLLM actually serve requests. It has a KV cache, a paged block allocator, continuous batching with a priority queue, and token streaming, in about 1,400 lines that run on a laptop CPU.

![The server loop: requests wait in a queue, then every decode step admits, decodes, samples, streams and retires, reading and writing one shared pool of KV blocks](docs/img/fig-overview.svg)

*Figure 1. The server loop. Every decode step does five things in order: it admits waiting requests whose prompt fits in free KV blocks, decodes one token for each running request, samples it, streams it, and retires the requests that are done. The pool at the bottom is the real state on tick 5 of the demo, just before the requests retire: each colour is one request's blocks, and white ones are free.*

## What this is

I built this in 51 small steps, one function each, going from a numerically stable softmax up to a benchmark harness. The steps started out in one long file. This repo is the same code split into eight files by topic, with tests and a write-up of how the pieces fit.

The model is teaching-sized: one attention layer, random weights and a 31-token vocabulary. A token here is a single character, usually a letter, not a word or part of a word as in real models. So "hello world" is 12 tokens: a start token, then one per character, the space included. [How it compares to a real engine](#how-it-compares-to-a-real-engine), near the end, lists what else is simplified.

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

You should see `17 passed`.

## How it fits together

Every request goes through the same loop (Figure 1). The server keeps two lists: requests waiting to start, ordered by priority, and requests that are running. Each decode step, which I'll also call a tick, does the same five things in order. Figure 2 shows them on the demo's first tick, one column per request.

![The demo's first decode step: admit, decode, sample, stream and retire, shown for each of the four requests with their KV blocks, tokens and chunks](docs/img/fig-one-step.svg)

*Figure 2. One decode step, the demo's first tick. Each column is one request. A strip is one KV block of 8 slots: a filled slot holds a K/V row, and the red slot is the row written on this tick.*

1. **Admit.** A waiting request joins while fewer than 4 are running and the free blocks can hold its prompt. All four fit, and their prompts fill 8 of the 32 blocks.
2. **Decode.** Each running request adds one K/V row and attends over all of its rows. `req-1` and `req-2` had two full blocks, so each needs a third.
3. **Sample.** Each request's logits become one token, which here is one character: `h`, `a`, `j` and `i`.
4. **Stream.** Each new token goes back to the client as a small chunk.
5. **Retire.** A request that used up its token budget, or produced the end-of-sequence token, leaves and gives its blocks back. Nobody is done after tick 1. All four finish on tick 5.

That's continuous batching in short: the batch is rebuilt on every step, not once per batch.

The code is split by topic, one file per part (Figure 3). A file never imports from one drawn above it, so you can read them from the bottom up.

![The eight files and their imports](docs/img/fig-code-map.svg)

*Figure 3. The eight files in `mini_infer/`. Arrows point at what a file imports. Imports already implied by another arrow are left out: `scheduler.py` also imports `sampling.py`, for example.*

## A request's journey

Figure 2 followed one tick across all four requests. Here is the other view: one request from the demo, followed across all of its ticks. The numbers are real: they come from running `demo.py` and recording what the server did on each step.

![Sequence diagram of req-0 from submit to response](docs/img/fig-journey.svg)

*Figure 4. The request "hello world" from submit to response. Each decode step is one tick. Ticks 2 to 4 look just like tick 1, so they're folded together.*

1. **Submit.** `submit_request` turns "hello world" into 12 token ids, `[1, 12, 9, 16, 16, 19, 4, 27, 19, 22, 16, 8]`: the `<bos>` token, then one id per character. It names the request `req-0` and pushes it onto the waiting queue with priority 0.
2. **Admit (tick 1).** The prompt needs `blocks_needed(12, 8) = 2` blocks of 8 slots. All 32 blocks are free and the batch has room, so it's admitted.
3. **Prefill.** The server computes K and V for all 12 prompt tokens and writes them into the paged cache. The allocator hands out blocks from the end of its free list, so `req-0` gets blocks 31 and 30.
4. **Decode (ticks 1 to 5).** On every tick, `continuous_batch_step` embeds the request's last token, writes one more K/V row, gathers all the rows back out of the blocks and runs attention over them to get the logits for the next token. At tick 5 the 17th row no longer fits in two blocks, so block 21 is added.
5. **Sample.** The logits go through temperature 1.0, top-k 5 and top-p 0.9, and one token is drawn. Over the five ticks that gives `h`, `s`, `h`, `z`, `c`.
6. **Stream.** Each new token goes out as a chunk like `{'request_id': 'req-0', 'token_id': 12, 'text': 'h', 'finished': False}`. The fifth one says `'finished': True`.
7. **Retire (tick 5).** Five tokens was the budget, so the request finishes with reason `"length"`, and blocks 31, 30 and 21 go back on the free list.
8. **Respond.** `build_completion_response` returns `{'request_id': 'req-0', 'text': 'hshzc', 'output_ids': [12, 23, 12, 30, 7], 'finish_reason': 'length'}`.

The other three requests ride along on the same ticks, which is the whole reason to batch.

## The four parts that make it a server

Each part below has the same two halves: what it does and why a server needs it, then how it works under the hood in this repo, with a figure whose numbered steps match the list under it.

### KV cache

#### What it does, and why it's needed

A transformer generates one token at a time, and each new token attends to every token before it. The keys and values of those earlier tokens never change, so computing them again on every step is wasted work. The KV cache keeps them.

For "hello world", producing five tokens without a cache means computing K and V for 12 rows, then 13, then 14, and so on: 70 rows in total. With the cache it's the 12 prompt rows once, then one new row per token: 16 rows (Figure 5a).

#### How it works under the hood

![Rows computed with and without a cache, and one decode step that appends row 13 and attends over all 13 rows](docs/img/fig-kv-cache.svg)

*Figure 5. (a) K/V rows computed for each new token, with and without a cache. (b) One decode step of the demo's single request, the one that writes row 13. The weights come out almost even because the model's weights are random.*

1. **Prefill.** `model_prefill` runs the whole prompt in one pass and writes its 12 K and V rows into a fresh cache.
2. **Project the newest token.** `model_decode_step` takes only the newest token, `i`, embeds it, and projects it to a query `q`, a key `k` and a value `v`.
3. **Append.** `k` and `v` become row 13. Rows 1 to 12 aren't touched.
4. **Attend.** `q` is compared with all 13 keys, which gives one weight per row. The weights add up to 1, and the output is the 13 value rows added up by those weights.
5. **Logits.** `Wo` and `W_out` turn that output into 31 logits, one per token in the vocabulary, and the next token, `c`, is sampled from them.

The test `test_decoding_with_the_cache_matches_recomputing_from_scratch` checks the promise all of this rests on: decoding with the cache gives the same logits as recomputing everything.

Code: `mini_infer/transformer.py`, steps 10 to 16.

### Paged attention and the block allocator

#### What it does, and why it's needed

A plain KV cache reserves room for the longest possible sequence, for every request, before it starts. The single-request cache in `transformer.py` reserves 64 rows, and the demo's single request uses 18 of them. That unused room limits how many requests fit in memory at once. Paged attention, the idea behind vLLM, stores the cache in small fixed-size blocks instead, much like an operating system pages memory, and hands them out as a request grows. The only waste left is the unused end of each request's last block, 7 slots for `req-0`, so less than one block per request.

#### How it works under the hood

![req-0's logical blocks, its block table, the shared pool, and the four steps that place row 17](docs/img/fig-paged-kv.svg)

*Figure 6. Paging in the demo at tick 5. (a) `req-0`'s 17 K/V rows fill two blocks and one slot of a third. (b) Its block table. (c) The pool shared by all four requests; the arrows follow the table. (d) What happens when row 17 arrives.*

There's one pool of 32 blocks with 8 token slots each, shared by every request:

1. **Count.** `blocks_needed` rounds up to whole blocks: 12 tokens need 2 blocks, 17 need 3.
2. **Hand out.** `allocate_block` takes a block off the end of the free list, which starts as 0 to 31, and adds it to the request's block table. That's why `req-0`, admitted first, gets blocks 31 and 30.
3. **Write.** `append_to_paged_cache` turns a row's position into a table entry (position // 8) and a slot (position % 8). The 17th row has position 16: entry 2, slot 0. Entry 2 doesn't exist yet, so it allocates block 21 first, then writes K and V there (Figure 6d).
4. **Read back.** `gather_kv_from_blocks` copies a request's rows back out in order, so the attention code can treat them as one array. Real engines skip this copy and read the blocks directly inside the attention kernel.
5. **Give back.** `free_sequence_blocks` returns all of a request's blocks to the free list when it's done.

Code: `mini_infer/paged_kv.py`, steps 17 to 25.

### Continuous batching and scheduling

#### What it does, and why it's needed

Batching lets one decode step serve many requests. The simple way, static batching, takes a group of requests and runs them until the longest one is done. Short requests finish early and their slot sits idle until the whole batch ends. Continuous batching, introduced by Orca, refills a slot on the very next step.

Figure 7 runs the same eight requests (3, 7, 2, 5, 6, 2, 4 and 3 tokens long) both ways, with room for four at a time. Static batching takes 13 steps. Continuous batching takes 9 and keeps 89% of the slots busy instead of 62%. The continuous schedule is recorded from this repo's server loop. The static one follows the rule `static_batch_generate` uses: a batch runs until its longest request is done.

![Static and continuous batching of the same eight requests](docs/img/fig-batching.svg)

*Figure 7. The same eight requests, four slots. Static batching holds a finished request's slot until the batch is over. Continuous batching hands it to the next request on the following step.*

#### How it works under the hood

![The waiting queue, the two admission checks, the running batch and the finished requests](docs/img/fig-scheduler.svg)

*Figure 8. The scheduler with the demo's four requests, submitted at priorities 0 to 3.*

1. **Queue.** `submit_request` pushes `(priority, counter, request)` onto a min-heap, so a smaller priority number comes out first. The counter is the heap's size at the time of the push.
2. **Admit.** At the start of every step, the server looks at the request at the top of the heap. It's admitted if fewer than `max_running` requests are running (4 in the demo) and there are enough free blocks for its prompt. If either check fails, admission stops until the next step.
3. **Prefill.** An admitted request has its prompt's K and V written into the paged cache, then joins the running batch.
4. **Decode.** `continuous_batch_step` makes one token for every running request.
5. **Retire.** A request is done when it has used its token budget or produced the end-of-sequence token. Its blocks go back to the free list, so the next step's admit can use them.

Code: `mini_infer/scheduler.py`, steps 34 to 41, for the batch step and the scheduler; `mini_infer/sequence.py`, steps 26 to 33, for a single request and the static batch.

### Streaming

#### What it does, and why it's needed

Nobody wants to wait for a whole answer before seeing the first word, so the server sends each token as soon as it exists. The client can show the text as it grows, instead of waiting for the last token.

#### How it works under the hood

![The chunks streamed for the four demo requests, tick by tick, with one chunk and one final response written out](docs/img/fig-stream.svg)

*Figure 9. The chunks for the demo's four requests, one per tick. The last chunk of each request has `finished: True`. Underneath, the first chunk of `req-0` and its final response, as the code returns them.*

1. **One chunk per token.** On every tick, `drive_until_complete` turns each new token into a chunk with `format_stream_chunk`. A chunk always has the same four keys: the request id, the token id, the token's text and `finished`.
2. **Hand it over.** `drive_until_complete` returns the chunks it made, and also keeps each one in `streams[request_id]`.
3. **Mark the end.** A request's last chunk says `finished: True`. Retiring the request stores its output ids, its chunks and a finish reason: `"length"` if it used up its token budget, `"eos"` if it produced the end-of-sequence token.
4. **Build the response.** `collect_request_output` and `build_completion_response` turn that record into the full text and the finish reason.

There's no network in this repo. In a real server these chunks would go out over HTTP as server-sent events.

Code: `mini_infer/server.py`, steps 42 to 46.

## The smaller pieces

### Sampling

The demo's first line runs the whole pipeline on five made-up logits (Figure 10). Dividing by a temperature of 0.8 makes the distribution sharper. Top-k keeps the k largest logits. Top-p keeps the smallest set of tokens whose probabilities add up to at least p. Softmax turns what's left into probabilities, and then the next token is either the most likely one (`greedy_select`) or a random draw (`sample_from_probs`).

![The sampling pipeline applied to five logits](docs/img/fig-sampling.svg)

*Figure 10. The demo's sampling example, stage by stage. After top-k and top-p only tokens 0 and 4 are left, with probabilities 0.22 and 0.78. Token 4 is drawn.*

Code: `mini_infer/sampling.py`, steps 1 to 6.

### Tokenizer

Every character in three short sentences becomes a token, after four special ones: `<pad>`, `<bos>`, `<eos>` and `<unk>`. That's 31 tokens. Anything it hasn't seen maps to `<unk>`.

Code: `mini_infer/tokenizer.py`, steps 7 to 9.

### Benchmark

`run_throughput_latency_benchmark` submits prompts, drives the server one step at a time and timestamps every chunk. From those events it computes the time to first token (TTFT), the average gap between tokens (inter-token latency, ITL), throughput, and percentiles of the TTFT. The clock is the decode step, not wall time, so the numbers describe the schedule rather than how fast your computer is (Figure 11).

![TTFT and inter-token latency on the benchmark's step clock](docs/img/fig-metrics.svg)

*Figure 11. The benchmark's three requests. All three start together, so the first token arrives one step after submit and every later token one step after the previous one.*

Code: `mini_infer/bench.py`, steps 47 to 51.

## Code map

```text
mini_infer/      the 51 functions, one file per part of the project
demo.py          the end-to-end demo
tests/           checks behind what this README says
docs/figures/    the script that draws the figures from real runs, its renderer and font
docs/img/        the figures
```

Every function still has its `# Step N` comment, which shows the order it was built in. The demo uses 41 of the 51 functions. The other ten are complete, but nothing in the demo calls them: `paged_attention_step`, `build_batch_step_input`, `batched_decode_step`, `static_batch_generate`, `has_free_capacity`, `run_continuous_batching`, `priority_queue_pop`, `select_admissions`, `preempt_sequence` and `schedule_step`.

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

## How it compares to a real engine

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

None of that changes how the serving parts work, which is the point.

## Where it could go next

- Preemption in the server loop: when the block pool runs out, pause the lowest-priority request and resume it later. The pieces are already in `scheduler.py`.
- Run each step's batch through one matrix multiply instead of a Python loop.
- Add positions (RoPE), an MLP and more layers, then load real weights.
- Chunked prefill, and a prefix cache so shared prompt prefixes are stored once.
- An HTTP endpoint that streams the chunks as server-sent events.

## Credits

- The project and its 51 steps come from [Deep-ML](https://www.deep-ml.com/projects/build-a-mini-llm-inference-server). Each function's docstring describes its step. `git log --reverse` shows the order I solved them in.
- Paged attention: Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023. This is the paper behind vLLM.
- Continuous batching: Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), OSDI 2022.
- The figures are drawn by `docs/figures/make_figures.py` from real runs of the code, in the style of [Excalidraw](https://excalidraw.com), with its font [Excalifont](https://plus.excalidraw.com/excalifont) (OFL-1.1). To redraw them: `pip install matplotlib brotli`, then `python docs/figures/make_figures.py`.

## License

MIT. See [LICENSE](LICENSE).
