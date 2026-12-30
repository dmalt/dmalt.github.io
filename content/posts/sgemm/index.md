---
title: SGEMM
date: 2026-11-23
draft: false
showTableOfContents: true
---

{{< katex >}}

## Setup

_Colab + local profiling info analysis._

To climb the ladder I used a completely free cloud setup, based on Google
Colab. Luckily, Colab gives access to the kernels' profiling information -- not
all platforms do. For those interested in following along, all the code for
this post lives in my [GitHub
repo](https://github.com/dmalt/cuda-sgemm-ladder).

For profiling the kernels I started with the CLI version of [NVIDIA's Nsight
Compute (NCU)
profiler](https://developer.nvidia.com/tools-overview/nsight-compute/get-started),
because I live in the terminal. That was a mistake: NCU has hundreds of metrics
and when you don't know what to look for, the discoverability that the GUI
provides becomes that much more important.

To marry the GUI with running the kernels in the cloud I used a split setup:

- run the NCU profiler on the Colab cloud machine
- download the profiler's reports
- analyze them locally using the NCU UI

I analyzed the profiling metrics together with Claude, constantly
cross-checking my grasp of what's going on. This AI ping-pong proved to
be very fruitful: because I aimed at fully understanding the underlying
mechanics, any inconsistencies in Claude's reasoning (of which there were many)
eventually surfaced. And every time I corrected its model of reality, it became
better at bootstrapping mine.

Now, to the specifics of my setup:

- I used [Boehm's repo](https://github.com/siboehm/SGEMM_CUDA) as a starting
  point, heavily refactoring the benchmarking harness and re-implementing every
  kernel from scratch.
- The GPU I used on Colab is one of the default ones: Nvidia T4 (Turing)
- I used a single matrix size to profile to save time: 4096x4096
- The durations I report below are the ones from the NCU profiler, see the note
  below.

> [!IMPORTANT] NCU durations.
> To make the results reproducible and to avoid thermal throttling issues, NCU
> locks the GPU clock at the base rate (585 MHz in my reports vs the maximum of
> 1590 MHz), so the durations should only be judged in comparison, not as
> absolute numbers.

The details on the Turing architecture implemented in T4 can be found in
[NVIDIA's whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf).

## Naive kernel (k1)

_Diagnosing memory coalescing issues with sectors/request._

<!-- markdownlint-disable -->
<!-- prettier-ignore-start -->
{{< kernel.inline "k1_naive" >}}
{{- $repo := "raw.githubusercontent.com/dmalt/cuda-sgemm-ladder" -}}
{{- $commit := "9aab5bdc67229b2d65ac391901b329e46ecbdb58" -}}
{{- $url := printf "https:%s%s/%s/src/kernels/%s.cuh" "//" $repo $commit (.Get 0) -}}
{{- with try (resources.GetRemote $url) -}}
  {{- if .Err -}}
    {{- errorf "kernel shortcode: %s" .Err -}}
  {{- else if not .Value -}}
    {{- errorf "kernel shortcode: %s not found" $url -}}
  {{- else -}}
    <details><summary>Full code: {{ $.Get 0 }}</summary>
    {{- transform.Highlight (strings.TrimSpace .Value.Content) "cpp" -}}
    </details>
  {{- end -}}
{{- end -}}
{{< /kernel.inline >}}
<!-- prettier-ignore-end -->
<!-- markdownlint-enable -->

The naive kernel is what anyone would expect: a triple nested loop, except that
the two outer loops are replaced by threads. Each thread computes one output
element: it iterates over the inner dimension `K` and accumulates the dot product
of a row of `A` and a column of `B` (click _> Full code: k1_naive_ just below the
section header to see the implementation).

Running the naive kernel took 6.07 seconds on the T4 with the clock locked at
the base rate -- very slow, no surprises there. Each of the \(4096^2\) output
elements needs \(4096\) pairs of floats, so assuming no caching we load
\(4096^3 \cdot 2 \cdot 4 \, \text{bytes} \approx 550 \, \text{GB}\) from DRAM.
In addition, the access pattern for matrix `A` is not ideal: we load the
elements that are placed in memory non-contiguously.

Let's look at the metrics to see if that explanation holds. Below is the table
from the **GPU Speed Of Light Throughput** section in NCU:

| Metric                      | Value | Metric                   |         Value |
| --------------------------- | ----: | ------------------------ | ------------: |
| Compute (SM) Throughput [%] |  6.05 | Duration [s]             |          6.07 |
| Memory Throughput [%]       | 49.95 | Elapsed Cycles [cycle]   |    3548917926 |
| L1/TEX Cache Throughput [%] | 99.90 | SM Active Cycles [cycle] | 3543884231.05 |
| L2 Cache Throughput [%]     |  1.17 | SM Frequency [Mhz]       |        585.00 |
| DRAM Throughput [%]         |  0.94 | DRAM Frequency [Ghz]     |          5.00 |

One thing that immediately catches the eye is that the kernel sits at 99.9%
**L1/TEX Cache Throughput** -- we are almost capped! Let's take a look at the
**Memory Workload Analysis -> Memory Chart** section to diagnose further:

![Memory graph](assets/21_naive_memory_graph.png)

We see that **L1/TEX Cache Hit Rate** is at 97.32%, so most of the GMEM
accesses actually do get cached! Overall we load 18.12GB of traffic from GMEM
to the on-chip memory, which is significant, but nowhere near the potential 550
GB maximum.

Another thing to notice is that the **GPU Speed Of Light Throughput -> DRAM
Throughput** is a mere 0.94%. The global memory pipeline is barely doing
anything! It tells us that those 18GB of global memory traffic are not really
the bottleneck.

The answer hides in one of the NCU optimization suggestions:

> On average, each warp of this workload spends 236.4 cycles being stalled
> waiting for the L1 instruction queue for local and global (LG) memory
> operations to be not full. Typically, this stall occurs only when executing
> local or global memory instructions extremely frequently. Avoid redundant
> global memory accesses. Try to avoid using thread-local memory by checking if
> dynamically indexed arrays are declared in local scope, or if the kernel has
> excessive register pressure causing spills. If applicable, consider combining
> multiple lower-width memory operations into fewer wider memory operations and
> try interleaving memory operations and math instructions. This stall type
> represents about 94.4% of the total average of 250.4 cycles between issuing
> two instructions.

TL;DR: out of 250 cycles the L1 cache instruction queue is full for 236.4
cycles on average and we're stalling behind it. Let's take a look at the **Warp
State Statistics** for the naive kernel:

![k1 warp state](assets/k21_warp_stats.png)

We see that same 236 out of 250 cycles figure for the **Stall LG Throttle**.
What's LG Throttle? To quote the Nvidia Developer blog on this, it's

> ... “average # of warps resident per issue cycle, waiting for a free entry in
> the LSU instruction queue”. LSU is Load/Store Unit, one of the functional
> units in a GPU SM.

So the warps are stalled waiting for the LSU pipeline. This pipeline is the one
that's responsible for the requests to L1. Let's check the **Compute Workload
Analysis** section, which reports utilization of the pipes, including LSU:

![k1 pipes](assets/k21_pipes.png)

It sits at a mere 6.05%. Same number as we saw in the **GPU Speed Of Light
Throughput** table above for **Compute (SM) Throughput**. The reason is that
Compute Throughput is an aggregate metric - it reports the maximum among
several other metrics, LSU being one of them.

But the important part is that LSU is nowhere near saturation. So it's not like
we make too many requests to the LSU. But it's still the pipe we're waiting
for. What does it mean? Every request takes a long time to process.

NCU again gives us a hint:

> The memory access pattern for global loads from L1TEX might not be optimal. On
> average, only 4.0 of the 32 bytes transmitted per sector are utilized by each
> thread. This could possibly be caused by a stride between threads.

It's trying to tell us that for each 4 bytes that we actually need from L1TEX,
we load 32.

To see why, we need to understand what a good memory access pattern should look
like. When we fetch data from L1, the access is structured in 32-byte blocks
(or 8 fp32 numbers), called sectors. Instructions to load the data from the
memory are organized per-warp, so for 32 lanes in a warp we are requesting 32
floating point numbers from L1. If these numbers are contiguous in memory, we
would touch 4 sectors to access 32 fp32 numbers: 4 sectors, 8 fp32's in each.
Such an access is called _coalesced_. If they are not, however, we would touch
up to 32 sectors in the worst case. And whenever we touch a sector on L1, the
whole sector gets moved.

> [!NOTE] Sectors and broadcasting
> The lanes don't have to request different numbers of course: some numbers
> could repeat, ultimately all 32 of them. In this case we don't need as
> many sectors; but 1 sector (or 8 fp32s) per request is a bare minimum.

There's another metric pointing at this.
If we look at the **Memory Workload Analysis** section and switch from **Memory
Chart** to **Memory Tables** in the dropdown next to the section title, we'll see
a whole bunch of stats in the **L1/TEX Cache** table. We're interested in the
column called **Sectors/Req**. For the **Global Load** row it reads 16.5.
This is very high! Again, ideally we should touch at most 4 if all the requested
numbers are different.

Let's see where this number comes from. Here's how we multiply a row of A by a
column of B:

```cpp
const uint tRow = blockIdx.x * blockDim.x + threadIdx.x;
const uint tCol = blockIdx.y * blockDim.y + threadIdx.y;
...
for (int iDot = 0; iDot < K; iDot++) {
  acc += A[tRow * K + iDot] * B[iDot * N + tCol];
}
```

Note that `threadIdx.x` is the 'fast' thread index, so when a warp is formed,
it's assembled of threads with the adjacent values of `threadIdx.x`.
For `A[tRow * K + iDot]`, lanes in a warp, following the `tRow` index, access
the elements of the row-major matrix A in a column-major fashion, so each of
the 32 accesses touches a unique sector, 32 sectors in total. Then,
for `B[iDot * N + tCol]`, `tCol` is slow-varying, so the index is the same for
each lane in the warp -- each lane loads the same element, resulting in a
broadcast access pattern: 1 sector/request. On average we get `(32 + 1)/2 =
16.5` sectors/request.

So what happens is because of the uncoalesced memory access every request loading
elements of matrix A touches 8x the data it needs, causing every request to be slow,
hence the low LSU throughput clogging up everything downstream.

Coming back to the L1/TEX Cache Throughput of 99.9%. It's also the aggregate
metric and, to tie it back to the sectors/request, I looked into what it's
composed of and what is the primary limiting one. It can be done similar to
this:

```sh
ncu --metrics breakdown:l1tex__throughput.avg.pct_of_peak_sustained_active \
    --kernel-name regex:k1_naive --launch-count 1 \
    ./build/sgemm 1
```

The output I got was as follows:

```txt
 Section: Command line profiler metrics
 --------------------------------------------------------------------- ... ------------
 Metric Name                                                           ... Metric Value
 --------------------------------------------------------------------- ... ------------
 ...
 tpc__l1tex_data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_active  ...        99.90
 ...
 --------------------------------------------------------------------- ... ------------

```

So the actual metric that's at 99.9% is
`tpc__l1tex_data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_active` and it
measures the LSU pipeline utilization inside the L1 unit. As you see, it all agrees
with the LG Throttle we saw from the **Warp State Statistics**.

Note that the metric mentions 'wavefronts'. Let's use this as an excuse to define
wavefronts here since they'll play an important role later on:

> Wavefront is a unique "work package" generated at the end of the processing
> stage for requests.

Importantly, when a warp generates a request, each request means at least one
wavefront, but the opposite is not necessarily true -- one request can also
translate into multiple wavefronts.

Now, back to our business. To conclude, the detailed metrics-grounded breakdown
of what happens is as follows:

- We try to load way too much from GMEM
- Most of the GMEM traffic gets cached in L1
- We load the cached elements of matrix A on L1 in an uncoalesced manner.
- This leads to a high number of sectors/request accessed.
- This in turn generates an elevated number of wavefronts
- The wavefronts flood the LSU unit inside L1, causing the 99.9% utilization
  and very long warp stalls.

## Coalesced kernel (k2, k2a)

_Identifying L1 as the bottleneck with the warp state statistics._

{{< kernel.inline "k2_coalesce" />}}

{{< kernel.inline "k2a_coalesce_indswap" />}}

To recap, we saw that the naive kernel suffers from coalescing issues when
reading the elements of matrix `A` from the global memory: `A` is stored in a
row-major order and we're accessing its column with a fast-varying thread index
`tRow`.

Note that at the same time the matrix `B` is read in its natural order,
albeit with a slow-varying index `tCol`. So let's just swap how `tRow` and
`tCol` are defined: make `tRow` slow and `tCol` fast:

```cpp
const uint tCol = blockIdx.x * blockDim.x + threadIdx.x;
const uint tRow = blockIdx.y * blockDim.y + threadIdx.y;
if (tRow < M && tCol < N) {
  float acc = 0.0;
  for (int iDot = 0; iDot < K; iDot++) {
    acc += A[tRow * K + iDot] * B[iDot * N + tCol];
  }
  C[tRow * N + tCol] = alpha * acc + beta * C[tRow * N + tCol];
}
```

> [!NOTE]
> [Boehm][boehm_post] does it differently here: he uses a single linear thread
> index `threadIdx.x` and manually wraps it into a 2D structure with:
>
> ```cpp
> const uint tCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);
> const uint tRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
> ```
>
> Our approach is equivalent. I just felt like bare swapping is a more atomic
> next step.

Now threads in the same warp load the same element of matrix A and
different, but contiguous in memory elements of matrix B.

After the fix we see more than a 13x improvement in the kernel duration: from
6s to 460 ms (NCU times). The metrics that we observed earlier
also look much better now:

- Compute (SM) Throughput: `6.05% -> 79.8%` (Bounded now by memory throughput,
  same `79.8%`)
- DRAM Throughput: `0.94% -> 12.05%`
- L1/TEX Cache Throughput: `99.9% -> 79.9%`
- Global Load Sectors/Req: `16.5 -> 2.5`
- Issued Warp Per Scheduler: `0.03 -> 0.41`
- Warp Cycles Per Issued Instruction: `250.39 -> 19.38 cycles`
- Stall LG Throttle: `236 -> 10.4 cycles`
- L1 <- L2 memory traffic: `61 -> 17 GB`
- FMA pipe utilization: `2.65% -> 37.41%`
- LSU pipe utilization: `6.05% -> 79.8%`

The 2.5 sectors/request is easy to verify: all lanes now load the same element
of `A` (1 sector) and 32 contiguous elements of `B` (4 sectors), so `(1 + 4)/2
= 2.5`.

All these metrics point to the same thing: the coalescing fix worked. The
Global Loads now touch far fewer sectors per request on average, the LSU unit
on L1 is not choking anymore because of how heavy the requests are and we don't
waste an absurd number of cycles on waiting for it in the warp scheduler. Good.

However, L1's LSU is still the busiest part of the kernel: the warp scheduler
still stalls most with that same LG Throttle, even though the drop
in the absolute amount of stall cycles there is drastic (blue: k2, green: k1):

![k2 warp stalls](assets/k2_warp_stalls.png)

Note also the LSU utilization rising from 6.05% to 79.8% (it's still what
bounds **Compute (SM) Throughput**, which is why we see the same 79.8% figure).
Moreover, it now closely matches the **L1/TEX Cache Throughput** of 79.9%: the
incoming requests (LSU) are served as cheaply as it gets by the cache (recall
that for k1 we had 6% vs 99.9%).

Altogether it points to the bottleneck shift: it's now about the number of
requests, not how expensive each one is.

Note also that the hit rate for L1 is still very high at 94.98%, so most
of the inefficiency of loading from global memory is absorbed by the L1 cache.

## Shared memory (k3)

_Shifting the bottleneck and how the intuition fails us._

{{< kernel.inline "k3_shared_mem" />}}

The standard next step here is to lay out the textbook argument about how
global memory is extremely slow and introduce the shared memory buffer to store
the chunks of `A` and `B` before computing the dot products, relying on the
fact that the elements of `A` and `B` are highly reusable (for the N x N
matrices each element of `A` is used N times). This is what Boehm does in his
worklog and I follow him here with my kernel 3.

But is it what we need? We've just seen that most of our loads are served by
the L1 cache, which physically is the same memory as SMEM. And our problem is
the number of requests: the inner loop still loads one element of A and one of
B per iteration, so there should be just as many of them. So preloading the
data into the shared memory should bring no performance improvement, right?

Well, it still does! The shared memory blocking kernel is about 40% faster: the
duration shrinks from 460.32ms to 331.04ms, so it's not insignificant. What the
hell? Let's check the metrics.

### Bad GMEM read pattern?

First, from the **Warp State Statistics** we see that the limiting factor is
not **Stall LG Throttle** anymore. Instead it's **Stall MIO Throttle** at 26.73
cycles (MIO is the pipeline concerning the shared memory among other things).
**Warp Cycles Per Issued Instruction** also worsened to 41.30 cycles. So for
the warps stalls we went from 10.4/19.38 (LG) to 26.73/41.30 (MIO) cycles --
much worse!

So how can it be faster? These are cycles _per instruction_, and the total
number of instructions went down from 17.7G to 6G. Each one takes 2.1x longer,
but there are almost 3x fewer of them, which gives the 1.4x speedup we see.

We know that k2 was limited by the number of memory load requests, so let's
check if those went down too, by comparing the **Memory Charts**. In k2 the
inner loop reads from L1, in k3 from the shared memory, so on the charts we
need to look at different arrows (highlighted). But physically it's the same
memory, so we should expect a request to cost about the same in both cases.
What can differ is how many requests we send:

![K2 memory workload](assets/k2_memory_workload.png)

---

![K3 memory workload](assets/k3_memory_workload.png)

And it does: the number of requests went down from 4.3G to 2.68G. We already
know that the global memory traffic is not the issue, so that must be it!

### SMEM SASS instructions

Let's try to calculate naively how many SMEM requests our kernel needs for a
\(4096 \times 4096\) matrix multiplication. First, the inner `iDot` loop is
`K=4096` iterations, and inside we need to load elements of A and B, from L1 in
case of k2 and from SMEM in case of k3. In case of k3 it happens in blocks but
the point still holds:

```cpp
for (int iDot = 0; iDot < K; iDot++) {
  acc += A[tRow * K + iDot] * B[iDot * N + tCol];
}
```

Then there are \(4096^2\) such loops, one per output element, with two loads per
iteration: \(4096^3 \cdot 2\) in total. That must be divided by 32, since the
requests are formed per warp, which gives \(4096^3 \cdot 2 / 32 =
4{,}294{,}967{,}296\) - our 4.3 G for k2 up to a small delta. The same should
be true for k3, but its number of requests is 1.6 times lower!

Let's take the same snippet from the k3 kernel (we go in blocks now, don't be
surprised):

```cpp
for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
  ...
  for (int iDot = 0; iDot < BLOCKSIZE; iDot++) {
    acc += As[tRow * BLOCKSIZE + iDot] * Bs[iDot * BLOCKSIZE + tCol];
  }
  ...
}
```

and see the SASS code that the compiler generated for its inner loop. The
instructions below are grouped and annotated by Claude for readability; it's
not the compiler's order. Note also that the `BLOCKSIZE` we statically define in
the code is 32.

```asm
// iterations 0-3
LDS.U.128 R8, [R29]               // A[0..3] -> R8..R11
LDS.U R30, [R0.X4+0x1000]         // B[0]
FFMA R8, R30, R8, R31             // acc += A[0] * B[0]
LDS.U R33, [R0.X4+0x1080]         // B[1]
FFMA R9, R33, R9, R8              // acc += A[1] * B[1]
LDS.U R34, [R0.X4+0x1100]         // B[2]
FFMA R10, R34, R10, R9            // acc += A[2] * B[2]
LDS.U R35, [R0.X4+0x1180]         // B[3]
FFMA R11, R35, R11, R10           // acc += A[3] * B[3]

// iterations 4-7
LDS.U.128 R16, [R29+0x10]         // A[4..7] -> R16..R19
LDS.U R37, [R0.X4+0x1200]         // B[4]
FFMA R16, R37, R16, R11           // acc += A[4] * B[4]
LDS.U R38, [R0.X4+0x1280]         // B[5]
FFMA R17, R38, R17, R16           // acc += A[5] * B[5]
LDS.U R39, [R0.X4+0x1300]         // B[6]
FFMA R18, R39, R18, R17           // acc += A[6] * B[6]
LDS.U R40, [R0.X4+0x1380]         // B[7]
FFMA R19, R40, R19, R18           // acc += A[7] * B[7]

// iterations 8-11
LDS.U.128 R12, [R29+0x20]         // A[8..11] -> R12..R15
LDS.U R41, [R0.X4+0x1400]         // B[8]
FFMA R12, R41, R12, R19           // acc += A[8] * B[8]
LDS.U R32, [R0.X4+0x1480]         // B[9]
FFMA R13, R32, R13, R12           // acc += A[9] * B[9]
LDS.U R42, [R0.X4+0x1500]         // B[10]
FFMA R13, R42, R14, R13           // acc += A[10] * B[10]
LDS.U R30, [R0.X4+0x1580]         // B[11]
FFMA R13, R30, R15, R13           // acc += A[11] * B[11]

// iterations 12-15
LDS.U.128 R4, [R29+0x30]          // A[12..15] -> R4..R7
LDS.U R31, [R0.X4+0x1600]         // B[12]
FFMA R4, R31, R4, R13             // acc += A[12] * B[12]
LDS.U R36, [R0.X4+0x1680]         // B[13]
FFMA R5, R36, R5, R4              // acc += A[13] * B[13]
LDS.U R37, [R0.X4+0x1700]         // B[14]
FFMA R5, R37, R6, R5              // acc += A[14] * B[14]
LDS.U R34, [R0.X4+0x1780]         // B[15]
FFMA R5, R34, R7, R5              // acc += A[15] * B[15]

// iterations 16-19
LDS.U.128 R8, [R29+0x40]          // A[16..19] -> R8..R11
LDS.U R33, [R0.X4+0x1800]         // B[16]
FFMA R5, R33, R8, R5              // acc += A[16] * B[16]
LDS.U R38, [R0.X4+0x1880]         // B[17]
FFMA R5, R38, R9, R5              // acc += A[17] * B[17]
LDS.U R39, [R0.X4+0x1900]         // B[18]
FFMA R10, R39, R10, R5            // acc += A[18] * B[18]
LDS.U R32, [R0.X4+0x1980]         // B[19]
FFMA R10, R32, R11, R10           // acc += A[19] * B[19]

// iterations 20-23
LDS.U.128 R16, [R29+0x50]         // A[20..23] -> R16..R19
LDS.U R35, [R0.X4+0x1a00]         // B[20]
FFMA R10, R35, R16, R10           // acc += A[20] * B[20]
LDS.U R30, [R0.X4+0x1a80]         // B[21]
FFMA R17, R30, R17, R10           // acc += A[21] * B[21]
LDS.U R31, [R0.X4+0x1b00]         // B[22]
FFMA R18, R31, R18, R17           // acc += A[22] * B[22]
LDS.U R36, [R0.X4+0x1b80]         // B[23]
FFMA R19, R36, R19, R18           // acc += A[23] * B[23]

// iterations 24-27
LDS.U.128 R12, [R29+0x60]         // A[24..27] -> R12..R15
LDS.U R37, [R0.X4+0x1c00]         // B[24]
FFMA R12, R37, R12, R19           // acc += A[24] * B[24]
LDS.U R34, [R0.X4+0x1c80]         // B[25]
FFMA R13, R34, R13, R12           // acc += A[25] * B[25]
LDS.U R8, [R0.X4+0x1d00]          // B[26]
FFMA R8, R8, R14, R13             // acc += A[26] * B[26]
LDS.U R9, [R0.X4+0x1d80]          // B[27]
FFMA R9, R9, R15, R8              // acc += A[27] * B[27]

// iterations 28-31
LDS.U.128 R4, [R29+0x70]          // A[28..31] -> R4..R7
LDS.U R33, [R0.X4+0x1e00]         // B[28]
FFMA R4, R33, R4, R9              // acc += A[28] * B[28]
LDS.U R11, [R0.X4+0x1e80]         // B[29]
FFMA R5, R11, R5, R4              // acc += A[29] * B[29]
LDS.U R16, [R0.X4+0x1f00]         // B[30]
FFMA R6, R16, R6, R5              // acc += A[30] * B[30]
LDS.U R10, [R0.X4+0x1f80]         // B[31]
FFMA R31, R10, R7, R6             // acc += A[31] * B[31]
```

So, two things to notice. First, the compiler uses the static `BLOCKSIZE=32`
knowledge and fully unrolls the loop. Second and most importantly, it uses the
vectorized `LDS.U.128` instructions to load 4 elements of A with one
instruction. That's new!

For comparison, here's the same SASS piece for k2:

```asm
IMAD.MOV.U32 R19, RZ, RZ, 0x4                // R19 = 4 (bytes per float)

// iteration iDot
IADD3 R4, R24, -0x3, RZ                      // index of A[iDot]
IMAD.WIDE.U32 R4, R4, R19, c[0x0][0x170]     // address = index * 4 + A (64-bit)
LDG.E.SYS R4, [R4]                           // A[iDot]
IMAD.WIDE.U32 R6, R28, R19, c[0x0][0x178]    // address = index * 4 + B (64-bit)
LDG.E.SYS R7, [R6]                           // B[iDot]
FFMA R4, R7, R4, R2                          // acc += A[iDot] * B[iDot]

// iteration iDot+1
IADD3 R8, R24, -0x2, RZ                      // index of A[iDot+1]
IMAD.WIDE.U32 R8, R8, R19, c[0x0][0x170]
LDG.E.SYS R8, [R8]                           // A[iDot+1]
IMAD.WIDE.U32 R10, R25, R19, c[0x0][0x178]
LDG.E.SYS R11, [R10]                         // B[iDot+1]
FFMA R4, R11, R8, R4                         // acc += A[iDot+1] * B[iDot+1]

// iteration iDot+2
IADD3 R12, R24, -0x1, RZ                     // index of A[iDot+2]
IMAD.WIDE.U32 R12, R12, R19, c[0x0][0x170]
LDG.E.SYS R12, [R12]                         // A[iDot+2]
IMAD.WIDE.U32 R14, R26, R19, c[0x0][0x178]
LDG.E.SYS R15, [R14]                         // B[iDot+2]
FFMA R4, R15, R12, R4                        // acc += A[iDot+2] * B[iDot+2]

// iteration iDot+3
IMAD.WIDE.U32 R16, R24, R19, c[0x0][0x170]
LDG.E.SYS R16, [R16]                         // A[iDot+3]
IMAD.WIDE.U32 R18, R27, R19, c[0x0][0x178]
LDG.E.SYS R19, [R18]                         // B[iDot+3]

// advance the indices and test the loop condition
IADD3 R23, R23, 0x4, RZ                      // loop counter += 4
IADD3 R24, R24, 0x4, RZ                      // A index += 4
IMAD R28, R29, 0x4, R28                      // B indices += 4 * R29
IMAD R25, R29, 0x4, R25
LEA R26, R29, R26, 0x2
LEA R27, R29, R27, 0x2
IADD3 R2, R30, R23, RZ                       // R2 is free: reused for loop test
ISETP.NE.AND P1, PT, R2, RZ, PT

// iteration iDot+3, continued
FFMA R2, R19, R16, R4                        // acc += A[iDot+3] * B[iDot+3]
@P1  BRA `(.L_x_2) 0x78526f25fb30            // back to iteration iDot

// remainder loop: one iteration per pass, for the leftover iterations
@!P0 BRA `(.L_x_0) 0x78526f25fe30
IMAD R20, R23, c[0x0][0x164], R20
IMAD R23, R3, c[0x0][0x168], R23
IMAD.IADD R20, R21, 0x1, R20
MOV R6, 0x4
IMAD.WIDE.U32 R4, R23, R6, c[0x0][0x170]
IMAD.WIDE.U32 R6, R20, R6, c[0x0][0x178]
LDG.E.SYS R4, [R4]                           // A[iDot]
LDG.E.SYS R7, [R6]                           // B[iDot]
IADD3 R22, R22, -0x1, RZ
IADD3 R23, R23, 0x1, RZ
ISETP.NE.AND P0, PT, R22, RZ, PT
IADD3 R20, R20, c[0x0][0x164], RZ
FFMA R2, R7, R4, R2                          // acc += A[iDot] * B[iDot]
```

So, no vectorized `LDG.128` loads for k2, only the bare `LDG`s. Is it possible
that using shared memory blocks merely enabled a better use of the vectorized
memory access -- and has nothing to do with data locality?

> [!NOTE]
> `LDG` is a global memory load instruction and we compare it against
> k3's `LDS`, which is for SMEM, but here it doesn't matter,
> since as we know those `LDG`s hit the L1 cache anyway.

### Compiler experiments

Let's take a look at the code for k3:

```cpp
template <const uint BLOCKSIZE>
__global__ void k3_shared_mem(int M, int N, int K, float alpha,
    const float *A, const float *B, float beta, float *C) {

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE;  // thread column
  const uint tRow = threadIdx.x / BLOCKSIZE;  // thread row

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[tRow * BLOCKSIZE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int iDot = 0; iDot < BLOCKSIZE; iDot++) {
      acc += As[tRow * BLOCKSIZE + iDot] * Bs[iDot * BLOCKSIZE + tCol];
    }
    __syncthreads();

  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}
```

We saw above that for the line
`acc += As[tRow * BLOCKSIZE + iDot] * Bs[iDot * BLOCKSIZE + tCol];`
when accessing `As[tRow * BLOCKSIZE + iDot]` the compiler
issues those `LDS.128` instructions. This was not happening before when loading
the elements of `A` from GMEM via L1 cache. What enabled it now? It is
`BLOCKSIZE` being a compile-time constant and set nicely to 32! Let's see why.

Vectorized loads only work with memory-aligned data and the
compiler needs to be able to prove that such alignment takes place.
Technically, the requirement is spelled out in the [Nvidia CUDA C++
guide](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#device-memory-accesses):

> Global memory instructions support reading or writing words of size equal to
> 1, 2, 4, 8, or 16 bytes. Any access (via a variable or a pointer) to data
> residing in global memory compiles to a single global memory instruction if
> and only if the size of the data type is 1, 2, 4, 8, or 16 bytes and the data
> is naturally aligned (i.e., its address is a multiple of that size).

(There's no similar passage regarding the shared memory access, but I believe
it's safe to assume the same holds for SMEM.)

So, in order for the compiler to read four fp32 elements of As (or A), `tRow *
BLOCKSIZE + iDot, tRow * BLOCKSIZE + iDot + 1, tRow * BLOCKSIZE + iDot + 2,
tRow * BLOCKSIZE + iDot + 3` as 16 bytes at once, the compiler needs each of
the underlying addresses to be a multiple of 16. Note that the matrix row
`tRow` is generally different between threads, so each thread reads a row of As
independently. Any address can be represented as `base + offset`. The offset
here would be the index into the array: `tRow * BLOCKSIZE + iDot`. So what we
really have is the condition `(base + sizeof(float) * (tRow * BLOCKSIZE + 4 *
j)) % 16 == 0` with `sizeof(float) = 4 bytes`, and the 4 appearing in `4 * j`
because we only need to consider alignment on the first element in the set of 4. It's not hard to see that this will hold only when both the `base` address
is a multiple of 16 and `BLOCKSIZE` is a multiple of 4.

The `base` address is usually aligned without any extra effort on our part. For
instance, SMEM has its own address space for each thread block, so the
addressing naturally starts at 0x0. For GMEM it's more tricky, but the
alignment should be guaranteed by `cudaMalloc`.

Finally, the compiler must know the bytes are aligned at compile time, hence
the importance of defining `BLOCKSIZE` as a compile-time constant.

This is all in theory. To check how it works in practice, I've coded 2
versions of the same kernel that attempt to disrupt the compiler's
optimizations by using the runtime version of `BLOCKSIZE` instead of the
compile-time one, k3a and k3b.

The difference with k3 is that for k3a the `BLOCKSIZE` parameter is completely
replaced by a runtime parameter `bs`, and for k3b `bs` replaces only the inner
loop limit -- at this point Claude suggested that k3's performance gain might
be related to the full unrolling of the inner loop, which would be hindered by
the loop bound unknown at compile time. The latter proved to be a dead end, but
k3b appeared to be interesting for a different reason.

```cpp
// Kernel 3a: full runtime geometry. `bs` replaces BLOCKSIZE everywhere
__global__ void k3a_shared_mem_runtime(int M, int N, int K,
    float alpha, const float *A, const float *B,
    float beta, float *C, int bs) {                        // <===

  __shared__ float As[32 * 32];
  __shared__ float Bs[32 * 32];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % bs;                      // <===
  const uint tRow = threadIdx.x / bs;                      // <===

  A += bkRow * bs * K;                                     // <===
  B += bkCol * bs;                                         // <===
  C += bs * (bkRow * N + bkCol);                           // <===

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += bs) {            // <===
    As[tRow * bs + tCol] = A[tRow * K + tCol];             // <===
    Bs[tRow * bs + tCol] = B[tRow * N + tCol];             // <===
    __syncthreads();

    A += bs;                                               // <===
    B += bs * N;                                           // <===

    for (int iDot = 0; iDot < bs; iDot++) {                // <===
      acc += As[tRow * bs + iDot] * Bs[iDot * bs + tCol];  // <===
    }
    __syncthreads();

  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

// Kernel 3b: identical to 3 except the inner loop trip count comes from `bs`.
template <const uint BLOCKSIZE>
__global__ void k3b_shared_mem_nounroll(int M, int N, int K,
    float alpha, const float *A, const float *B, float beta, float *C, int bs) {

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE;
  const uint tRow = threadIdx.x / BLOCKSIZE;

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[tRow * BLOCKSIZE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int iDot = 0; iDot < bs; iDot++) {                         // <===
      acc += As[tRow * BLOCKSIZE + iDot] * Bs[iDot * BLOCKSIZE + tCol];
    }
    __syncthreads();

  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}
```

So what's the performance for these two kernels? A reminder: k3 was at 331 ms.

- k3a: 447 ms
- k3b: 354 ms

So replacing the `BLOCKSIZE` with a runtime variable puts the SMEM blocking
kernel back to k2's performance, while having the same tiling
structure and therefore the same data locality as k3!

Let's take a look at the number of `SMEM` requests for these two kernels:

- k3a: 4.29 G
- k3b: 3.22 G

So k3a is back to 2 requests/iteration -- no vectorization (confirmed by its
SASS). But k3b is weird: some vectorization is there, but it's not the same as
k3. SASS sheds light on it:

![K3b inner loop SASS](assets/k31_sass.png)

So it uses `LDS.U.64` instructions! Why not `LDS.U.128`? I don't know. But that
explains the difference in the requests total.

#### Breaking alignment

To nail down the alignment assumption, I ran 3 more versions of k3,
changing the size of `As` so that its number of columns is not such a nice
power of 2 as `BLOCKSIZE`, to see if it breaks things as expected.
The used values are:

- `STRIDE=43` -- an odd number, should completely break alignment
- `STRIDE=46` -- even number, but not a multiple of 4 -- `LDS.128` shouldn't be
  possible, but `LDS.64` still should.
- `STRIDE=48` -- a multiple of 4, but not a power of 2 as in the original.
  To exclude any power of 2 magic.

|                       |       |          |           |
| --------------------- | ----- | -------- | --------- |
| `As` STRIDE           | 43    | 46       | 48        |
| duration, ms          | 431   | 338      | 330       |
| `As` load instruction | `LDS` | `LDS.64` | `LDS.128` |

As expected, the times fell into the same performance bins as their counterparts:

|              |             |                |                |
| ------------ | ----------- | -------------- | -------------- |
| kernel       | k3a (`LDS`) | k3b (`LDS.64`) | k3 (`LDS.128`) |
| duration, ms | 447         | 354            | 331            |

Another puzzling thing is that despite the number of requests to SMEM being
significantly higher for k3b vs k3 (3.22 G vs 2.68 G) performance stays roughly
on par: 354 ms vs 331 ms. How can this be? The reason is that requests don't
necessarily measure the same amount of work. This is where the concept of a
wavefront comes in handy again. Let's dig into the **Memory Workload
Analysis -> Memory Tables** section to see how many wavefronts those requests
generated for our kernels:

| kernel | Requests   | Wavefronts |
| ------ | ---------- | ---------- |
| k2     | 4295491584 | 4295491584 |
| k3     | 2684354560 | 3221225472 |
| k3a    | 4294967296 | 4294967296 |
| k3b    | 3221225472 | 3221225472 |

(k2 - global loads, k3, k3a and k3b - shared loads).

So we see that k3 is the only kernel for which the number of requests doesn't
match the number of wavefronts. Likely, what happens here is that `LDS.U.128`
is translated into 2 wavefronts, while `LDS.U.64` - into 1. Using the same
arithmetic, but with 1.25 and 1.5 LDS/iteration instead of 2 we get exactly
2.68 G and 3.22 G requests. Note that the wavefronts number matches the
kernels' performance: k3 is on par with k3b, while k2 is similar to k3a.

##### K3's conclusion

What did we learn from this deep dive? I guess I can boil it down to the following:

1. Shared memory blocking didn't speed up the kernel through data reuse. With
   scalar `LDS` loads from shared memory it is as slow as k2. The gain comes
   from the compiler's vectorized `LDS.128` loads of `As`, which cut the number
   of wavefronts, and the compiler can only emit them when it can prove the
   rows are aligned.
2. Looking at SASS alongside the metrics can provide valuable insights into the
   kernel's performance. And sometimes it's the only way.
3. Sometimes a better kernel means worse metrics. The kernel stalls about 2x
   longer per instruction (41.30 vs 19.38 cycles) but executes about 3x fewer
   instructions (6G vs 17.7G), which nets out to the 1.4x speedup.

## 1D blocktiling (k4)

_Attacking the MIO._

{{< kernel.inline "k4_1d_blocktiling" />}}

We saw that the shared memory pipeline (MIO) is still the main stall reason for
k3. The next kernel's optimization is pointed directly at this: we increase
the arithmetic intensity of the kernel by going from computing a single output
element per thread to computing multiple. This should reduce the pressure on
the shared memory due to the better data reuse: every element loaded from SMEM
now feeds several FMAs instead of one.

And that indeed holds!
Kernel duration improved to 149 ms. We also see far fewer requests to SMEM
(805 306 368 for the Shared Load with 1 342 177 280 wavefronts).

**Instruction Statistics** for the first time show floating point operations as
the most prominent type:

![k4 instruction statistics](assets/k26_instruction_stats.png)

**Stall MIO Throttle** is still the leading cause of stalls, but the metrics are much
better: 6.05 cycles out of 15.66 cycles in total **Warp Cycles Per Issued
Instruction**. It hints towards the next optimization: easing the shared memory load
even further with 2D blocktiling.

![k4 warp stalls](assets/k26_warp_stalls.png)

> [!NOTE]
> In his post Boehm suggests that `Bs` is loaded with `LDS.128`
> instructions. That's a mixup! In reality it's As that's wide-loaded, as we saw
> before when we zoomed in on k3's performance and SASS. It also suggests that
> it's fine to read As non-contiguously in the inner loop: the compiler recognizes
> that we read the whole BK \* TM chunk in two nested loops and optimizes the
> loads for us.

Another notable thing is that occupancy dropped to 50% because of the registers
limit. I tried increasing it back to 100% by compiling with `-maxrregcount=64`,
which indeed raised the occupancy, but the duration stayed roughly the same:
147 ms. Possibly what happens is we're still being limited by the shared memory,
so adding more warps simply means longer queues.

## 2D blocktiling (k5)

_Performance gains and bank conflicts._

{{< kernel.inline "k5_2d_blocktiling" />}}

Continuing the improvement on that same shared memory access path, the 2D
blocktiling kernel brings the duration further down to 76.4 ms -- a 2x
improvement, like in the original post.

We also see much better arithmetic pipe utilization (blue: k5, green: k4):

![k5 pipes utilization](assets/k27_pipes.png)

We also see the increased utilization of L1 cache again: the hit rate for k5
sits at 18.8% vs 0.77% for k4. How can the cache be utilized if we only load each
element once?
This is likely caused by loading of the matrix C from the global memory.
Remember the sectors/request story from the naive kernel diagnosis? Let's consider
how we load `C`:

```cpp
for (int iTM = 0; iTM < TM; ++iTM) {
  for (int iTN = 0; iTN < TN; ++iTN) {
    index = (tRow * TM + iTM) * N + tCol * TN + iTN;
    C[index] = alpha * threadResults[iTM * TN + iTN] + beta * C[index];
  }
}
```

What happens here is not dissimilar to k1. Global memory is read in 32-byte
sectors. Because the elements we load within the same warp (indexed by `tCol`)
are non-contiguous in memory, each 32-byte sector contains both the data we've
just asked for and the neighbouring elements we don't need yet. We can indirectly
confirm this by looking at sectors/request statistics for L1. For k5 we see this
value to be 4.37. Let's see if the napkin math agrees:

We have \(M = N = K = 4096\), \(BM = BN = 128\) and
\(BK = TM = TN = 8\), so

$$
\begin{aligned}
\text{blocks} &= \frac{M}{BM} \cdot \frac{N}{BN} = 32 \cdot 32 = 2^{10} \\
\text{K-steps} &= \frac{K}{BK} = 512 = 2^9
\end{aligned}
$$

Let's start with loading the tiles of A and B from global to shared memory. Per
K-step a block loads \(BM \cdot BK = 1024\) floats of A and \(BK \cdot BN =
1024\) floats of B. One warp request covers 32 floats, which gives 32 requests
for A and 32 for B, or \(2 \cdot 32 = 2^6\) in total. These loads are fully
coalesced, so it's 4 sectors/request:

$$
\begin{aligned}
\text{requests} &= \underbrace{1024}_{\text{blocks}=2^{10}} \cdot \underbrace{512}_{\text{K-steps}=2^9} \cdot 2^6 = 2^{25} \\
\text{sectors} &= 2^{25} \cdot 4 = 2^{27}
\end{aligned}
$$

Then, C is loaded in the epilogue. There's one warp request per 32 elements of
C, and each thread touches its own sector, so it's 32 sectors/request:

$$
\begin{aligned}
\text{requests} &= \frac{M \cdot N}{32} = 2^{19} \\
\text{sectors} &= 2^{19} \cdot 32 = 2^{24}
\end{aligned}
$$

On average we get:

$$
\frac{\text{sectors}}{\text{requests}} = \frac{2^{27} + 2^{24}}{2^{25} + 2^{19}} = \frac{2^8 + 2^5}{2^6 + 1} = \frac{288}{65} \approx 4.43
$$

So we get estimated 4.43 vs 4.37 measured sectors/request. I say close enough:)

Now, to get that L1 hit rate we need to mention a few things:

1. L1 hit rate considers accessed sectors, not requests
2. Both loads and stores are accounted; stores are always counted as hits
3. The miss rate for C loads is 1 out of 8. Each thread owns a block of
   `TN = 8` adjacent floats in a row of C, and since an L1 sector is 32 bytes,
   that block is exactly one sector. With `iTN = 0` each thread loads the first
   float of its block: a miss that brings in the whole sector. The loads for
   `iTN = 1..7` read the same sector again and hit.
4. Tile loads always miss cache -- we always load unique elements from A and B.

<!-- TODO: add a diagram for point 3 -->

Having that in mind, here's what we get for the napkin L1 hit rate:

- C loads: \(2^{24}\) sectors, of which \(2^{24} \cdot \frac{7}{8}\) are hits
- C stores: \(2^{24}\) sectors, all counted as hits
- Tile loads: \(2^{27}\) sectors, no hits

$$
\text{hit rate} = \frac{2^{24} \cdot \frac{7}{8} + 2^{24}}{2^{27} + 2^{24} + 2^{24}} = \frac{\frac{7}{8} + 1}{8 + 1 + 1} = 0.1875
$$

So, 18.75% napkin vs 18.8% measured. Pretty cool! That being said, the number
of requests to load and store C is still tiny compared to the tile loads
(\(2^{19}\) vs \(2^{25}\)), and those are only the GMEM loads -- most of the work is
still loading from SMEM. So it doesn't affect performance. It's just nice to
see how we can reason about some of these metrics even when they're puzzling at
first.

Let's get back to things that are actually crucial for the kernel performance.

Shared memory requests are down to 167772160 (-79.17% vs k4) and the
wavefronts - to 738197504 (-45.00% vs k4). Interestingly, for the first time we see bank
conflicts on the shared loads, 301 989 888 in total.
This will be the main theme of the final kernel, so let's see where they come from.

Bank conflicts can be examined on a per-line basis in the **Source** tab:

![k5 bank conflicts](assets/k27_bank_conflicts_per_line.png)

The metric that shows the bank conflicts is called **L1 Wavefronts Shared Excessive**.
Excessive wavefronts are indeed what results from the bank conflicts: whenever
a conflict occurs, the work is split into non-conflicting parts and queued up.

We see that the line `regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];` is
responsible for 88.89% of the total excessive wavefronts (the remaining 11.11% is
attributed to the line `regTM[iTM] = As[(iTM + tRow * TM) * BK + iDot];`, but
let's focus on `Bs` - the reasoning is similar.)

To figure out what's conflicting we need to see what indices a single warp
produces, modulo the number of banks (32). Let's say `iDot` and `iTN` are 0.
With \(TN = 8\) we have \((tCol \cdot TN) \bmod 32 = 8 \cdot (tCol \bmod 4)\),
so we only access 4 different banks out of 32 here. Let's remember this,
we'll come back to it very soon.

Let's look further at SASS for the shared memory load instructions. Here's a
surprise: for loading `As` we see the mixture of `LDS` and `LDS.128`.

```cpp
for (int iDot = 0; iDot < BK; ++iDot) {
  for (int iTM = 0; iTM < TM; ++iTM) {
    regTM[iTM] = As[(iTM + tRow * TM) * BK + iDot];
  }
  ...
}
```

The SASS below shows the load instructions highlighted by the profiler for
`regTM[iTM] = As[(iTM + tRow * TM) * BK + iDot];`. The lines are again grouped
and annotated by Claude:

```asm
// As row = BK floats = 0x20 bytes; R6 points at the thread's first row (tRow * TM)

// 8 x LDS: iDot = 0 of each row
LDS.U     R104, [R6.X4]          // row 0
LDS.U     R38,  [R6.X4+0x20]     // row 1
LDS.U     R120, [R6.X4+0x40]     // row 2
LDS.U     R20,  [R6.X4+0x60]     // row 3
LDS.U     R34,  [R6.X4+0x80]     // row 4
LDS.U     R32,  [R6.X4+0xa0]     // row 5
LDS.U     R31,  [R6.X4+0xc0]     // row 6
LDS.U     R29,  [R6.X4+0xe0]     // row 7

// 8 x LDS.128: iDot = 0..3 of each row (iDot = 0 loaded again)
LDS.U.128 R52, [R6.X4]           // row 0
LDS.U.128 R48, [R6.X4+0x20]      // row 1
LDS.U.128 R44, [R6.X4+0x40]      // row 2
LDS.U.128 R40, [R6.X4+0x60]      // row 3
LDS.U.128 R36, [R6.X4+0x80]      // row 4
LDS.U.128 R32, [R6.X4+0xa0]      // row 5
LDS.U.128 R28, [R6.X4+0xc0]      // row 6
LDS.U.128 R16, [R6.X4+0xe0]      // row 7

// 8 x LDS.128: iDot = 4..7 of each row
LDS.U.128 R24, [R6.X4+0x10]      // row 0
LDS.U.128 R52, [R6.X4+0x30]      // row 1
LDS.U.128 R44, [R6.X4+0x50]      // row 2
LDS.U.128 R36, [R6.X4+0x70]      // row 3
LDS.U.128 R32, [R6.X4+0x90]      // row 4
LDS.U.128 R48, [R6.X4+0xb0]      // row 5
LDS.U.128 R40, [R6.X4+0xd0]      // row 6
LDS.U.128 R56, [R6.X4+0xf0]      // row 7
```

Something funky is going on there: most of the data are already loaded with
`LDS.128`. Likely, the compiler again is able to reason about both `iDot` and
`iTM` loops at the same time and figure out the wide loads are possible.

As expected, the `Bs` loading loop (below) uses `LDS.128` everywhere. 'As expected'
because the fast variable iterates over the contiguous bytes.

```cpp
for (int iTN = 0; iTN < TN; ++iTN) {
  regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];
}
```

And the most important part, the warp stalls are significantly reduced, but
**Stall MIO Throttle** remains the main warp stalling factor:

![k5 warp stalls](assets/k27_warp_stalls.png)

## Vectorization (k6) {#k6}

_Less of an issue than it appears._

{{< kernel.inline "k6_vectorize" />}}

The next kernel in the ladder aims to optimize the memory access by manually
forcing those wide loads that we already saw the compiler using when the conditions
are right.

In the k5 section we saw that most of the `As` loads are already
in the wide `LDS.128` form, so it's not a big surprise that this kernel is
only marginally faster than the previous one with a 7.3% speedup down to 70.8 ms.

Inspecting SASS for it confirms that all of the load instructions for As are now
vectorized, as well as the global loads: we see `LDS.128` and `LDG.128`
respectively. For `float4 tmp = reinterpret_cast<float4 *>(&A[loadRowA * K +
loadColA * WLS])[0];` (`WLS = 4`) we have (no loop unrolling):

```asm
MOV R40, UR6
MOV R41, UR7
IMAD R25, R86, c[0x0][0x168], R25
IMAD.WIDE.U32 R40, R25, 0x4, R40
LDG.E.128.SYS R40, [R40]
```

And for `regTM[iTM] = As[iDot * BM + tRow * TM + iTM];` the instructions
are scattered and interleaved with those for the other lines, but all of the
`LDS` ones appear in the `LDS.U.128` form.

Our most important metric so far, **Stall MIO Throttle**, is down by 35% to 2.35
and is still the main stall reason (see the figure below).
Shared-load requests drop by 20% (168M -> 134M) but wavefronts only by 9% (738M
-> 671M). Note the correlation with the speedup of 7.3%.

![k6 warp stalls](assets/k28_warp_stalls.png)

Coming back to the bank conflicts, for the shared loads those are down by 11%,
but 16777216 new shared store conflicts were introduced. The lines
responsible are the same, except the `As` stores are now split:

![k6 bank conflicts](assets/k28_bank_conflicts_per_line.png)

So, since the MIO Throttle is still the main issue, the bank conflicts look
like an obvious next target to tackle it.

But first, let's napkin-math the number of shared-load wavefronts and see if we
can arrive at the measured 671088640. I'll count per warp per K-step (one
iteration of the outer `bkIdx` loop, `K / BK = 512` of them) and multiply by
the number of warps and K-steps at the end. Within one K-step, the inner loop
below runs `iDot` over `BK = 8` values. Recall that with 256
threads per block, `tRow = threadIdx.x / 16` and `tCol = threadIdx.x % 16`, so
a warp holds two values of `tRow`, each with `tCol` running from 0 to 15.

```cpp
for (int iDot = 0; iDot < BK; ++iDot) {
  for (int iTM = 0; iTM < TM; ++iTM) {
    regTM[iTM] = As[iDot * BM + tRow * TM + iTM];
  }
  for (int iTN = 0; iTN < TN; ++iTN) {
    regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];
  }
  ...
}
```

> [!NOTE] Calculating the wavefronts.
> As I quickly found out, it can be quite
> tricky. Combination of the wide loads, broadcasting and bank conflicts
> sometimes gives quite unpredictable results. To the best of my knowledge, for
> the 128-bit loads it sums up to the following:
>
> 1. SMEM bandwidth is limited by 32 banks x 4 bytes = 128 bytes per wavefront.
>    With the wide loads we request 16 bytes x 32 lanes = 512 bytes, so the
>    work is split into 4 quarter-warp stages.
>    [This](https://forums.developer.nvidia.com/t/128-bit-access-bank-conflict/287039)
>    NVIDIA forum discussion confirms it to an extent.
> 2. Sometimes the wavefronts can be merged back together. We observed this for
>    k3, for the `As` loads, where each lane accessed the same element
>    resulting in 2 wavefronts in total. Spoiler: we'll see more of this
>    further down the line. Below are the merge rules that fit my observations
>    (I've tried to confirm these with docs, but to no avail):
>    1. Wavefronts can only be merged within half-warps, so one 128b load can
>       result in 2 wavefronts at the minimum (the k3 2 wavefronts example)
>    2. If a quarter-warp is already saturated at 128 bytes, the merge doesn't
>       happen (see sections [k6](#k6) and [k8](#k8)).

### `As` wavefronts

First, for `regTM[iTM] = As[iDot * BM + tRow * TM + iTM];`. Each thread loads
`TM = 8` floats per `iDot` with 2 `LDS.128` instructions (`2 x float4`), so
it's `8 * 2 = 16` instructions per K-step. Within one instruction, the 16 lanes
of one `tRow` all read the same `float4` (a broadcast), and the other 16 lanes
read another `float4` 8 floats further. That's 8 different floats in 8
different banks per one issued `LDS.U.128`, so one wavefront should be enough.
A broadcast `LDS.128` resolves into 2 wavefronts (our empirical rule, but
others also report it, see
[this blogpost](https://feldmann.nyc/blog/smem-microbenchmarks) and
[this stackoverflow discussion](https://stackoverflow.com/questions/79972685/how-to-calculate-wavefronts-when-broadcasting)),
giving `16 * 2 = 32` wavefronts per warp per K-step.

### `Bs` wavefronts

Now, for `regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];` we again have 16
`LDS.U.128` instructions per K-step, but they are not broadcasts: `tCol` is the
fast index, so the 16 values of `tCol` ask for 16 different `float4`'s (the second
`tRow` asks for the same ones).

Following the 4-stages model, the baseline for each of these instructions is 4
wavefronts. Each quarter-warp asks for 8 `float4`'s, but those live on the
conflicting banks: `(tCol * 8) % 32 = 8 * (tCol % 4)`, so for `tCol = 0..7` we
get a 2-way conflict. So for the 4 quarter-warps we get 8 wavefronts, 4 of
which are due to the bank conflicts (note, each quarter-warp is saturated: `8 *
float4 = 128 bytes`, so by our empirical rule the merge shouldn't happen). So
in total, for 16 `LDS.U.128` we should get `16 * 8 = 128` wavefronts.

In total, we get 32 + 128 = 160 wavefronts per warp per K-step. With 4096^2 /
64 / 32 = 8192 warps and K / BK = 512 K-steps that's 160 x 512 x 8192 =
671088640 -- exactly the measured number, which confirms both assumptions. NCU
counts 4 of the 8 `Bs` wavefronts per instruction as bank conflicts: `4 * 16 *
512 * 8192 = 268435456`, exactly the reported number of shared-load bank
conflicts in the **Memory Workload Analysis** section. Those are what we're going
after next.

One important observation from this math: a wavefront reads at most 32 floats,
one per bank. So when a warp needs 32 different floats from 32 different banks,
a scalar `LDS` already gets them in one wavefront, and vectorization can't
reduce the number of wavefronts, only the number of instructions.

## Bank conflicts (k7) {#k7}

_Topple the throttle._

{{< kernel.inline "k7_bank_conflicts" />}}

Solving the bank conflicts didn't do much for Boehm apart from making the
kernels slower on his A6000. In my experiments on a T4, however, resolving the
bank conflicts resulted in a 12% boost from 70.81 down to 62.47 ms.

And for the first time we see that SMEM is not the main cause of the warp
stalls! **Stall MIO Throttle** at 1.41 cycles subsided to **Stall Not Selected**
with 1.87 cycles out of 8.07 **Warp Cycles Per Issued Instruction**:

![k7 warp stalls](assets/k29_warp_stalls.png)

> [!NOTE]
> Stall Not Selected means that the warp was ready, but another warp was
> selected instead. It's not really a stall. [Nvidia docs on
> this](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-stall-reasons)

Regarding the bank conflicts themselves, we see from the **Memory Workload
Analysis -> Memory Tables -> Shared Memory** table that for the shared loads they are gone
completely:

|                    | ... | Bank Conflicts       |
| ------------------ | --- | -------------------- |
| Shared Load        | ... | **0 (-100%)**        |
| Shared Load Matrix | ... |                      |
| Shared Store       | ... | **33554432 (+100%)** |
| Shared Atomic      | ... | 0 (+0%)              |
| Other              | ... | 0 (+0%)              |
| **Total**          | ... | 33554432 (-88.24%)   |

At the same time, the Shared Store conflicts are up by 100%. Shared stores are
not the problem however: those are the minority -- total is still down by 88%.

For curiosity let's look at the **L1 Wavefronts Shared Excessive** metric to see
where the shared store conflicts originate from:

![k7 bank conflicts](assets/k29_bank_conflicts_per_line.png)

We see that they are now equally split between the lines loading `As` and `Bs`
into the shared memory.

The number of Shared Memory Load requests is up by 150% to 335544320, but the
wavefronts number is actually down by 40%: 402653184 vs 671088640. Let's again
napkin-math it. The difference between k6 and k7 is in the `Bs` shared loads:

```cpp
regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN]; // k6

regTN[iTN] = Bs[iDot * BN + iTN * k + tCol];  // k7
// N.B.: k = BN / TN = 16
```

The number of the wrapping loop iterations is the same for both, so let's just
look at the wavefronts generated by this one line per the `iTN` loop. For k6
we have 2 `LDS.U.128` instructions to load the 8 floats per thread at 8
wavefronts per iteration (see the k6 section), so for one warp: `2 * 8 = 16`
wavefronts. For k7, the SASS shows 8 scalar `LDS.U` instructions. `tCol` is
the fast index here, running from 0 to 15, so we access 16 different banks
without conflicts (but with multicasts). This gives us 1 wavefront per
instruction, or 8 wavefronts in total. For loading `As` we have `regTM[iTM] =
As[iDot * BM + tRow * TM + iTM];` in both cases, which produces 2 `LDS.U.128`
broadcasts at 2 wavefronts each totalling 4 wavefronts. So altogether we have 20
wavefronts for k6 and 12 wavefronts for k7, (20 - 12) / 20 = 40%.

| What we load     | k6 instructions | k6 wavefronts | k7 instructions | k7 wavefronts |
| ---------------- | --------------- | ------------- | --------------- | ------------- |
| `As`             | 2 x `LDS.U.128` | 2 x 2 = 4     | 2 x `LDS.U.128` | 2 x 2 = 4     |
| `Bs`             | 2 x `LDS.U.128` | 2 x 8 = 16    | 8 x `LDS.U`     | 8 x 1 = 8     |
| total            | 4               | 20            | 10              | 12            |
| total per kernel | 134,217,728     | 671,088,640   | 335,544,320     | 402,653,184   |

The ultimate limit we should hit for an optimal kernel is the floating point
arithmetic (FMA) pipeline. For k7 it's at 74.15% utilization, suggesting
another 25% duration cut should be theoretically possible.

![k7 pipes utilization](assets/k29_pipes.png)

What's holding us back? Let's take another look at the **Warp State Statistics**:

![k7 warp stalls](assets/k29_warp_stalls.png)

We see that even though MIO Throttle is not at the top anymore, it's still the
top stall reason we can do something about. Indeed, Stall Not Selected is
not really a stall, as we discussed earlier, and **Stall Math Pipe Throttle** is what
we should see on top for the compute-bound kernel (which SGEMM is).

MIO Throttle really boils down to two things:

1. how many SMEM instructions we execute
2. how much time each one takes

Previously we've been attacking both by reducing the number of wavefronts: the
fewer instructions we get and the fewer wavefronts each translates into the
better. The bank conflicts that caused extra wavefronts are not an issue
anymore at the cost of the wide loads when copying Bs into registers.

Each scalar load instruction for `Bs` currently loads 32 floats, 16 of which
are different (by the number of values `tCol` takes) with just one wavefront
(broadcasting). So we're reaching a limit here in terms of wavefronts optimization per
the load instruction. The two things that are still in our power though are:

1. The arithmetic intensity: increasing the portion of the matrix C each thread
   owns means less MIO pipe pressure per FFMA. Note, that we're limited here by
   occupancy: at some point we'd run out of registers to issue enough warps
   necessary to hide latency.
2. The number of MIO instructions. Perhaps we could still rearrange the data,
   so that we could use fewer, wide loads, while being bank-conflicts-free?

We'll address both points in the last section.

## Warptiling (k8, k8a, k8b) {#k8}

{{< kernel.inline "k8_warptiling" />}}

### Warptiling idea

The idea behind warptiling is somewhat convoluted, but it really boils down to
the following observation.

In k7 we've been able to resolve the bank conflicts by rearranging the
elements of the matrix `B` in such a way that threads within one warp read the
contiguous batch of elements. Since the elements are consecutive, we never go
past 32 SMEM banks, so we get no conflicts. This comes at a cost of breaking
the continuity for the within-thread looping index `iTN`. Instead one thread
accesses the elements strided by `BN/TN`.

This is not the only way to rearrange the elements of `Bs` in a conflict-free
manner. But doing so requires arranging the threads of a single warp in
a 2D structure, which I call the 'lane tile' (Boehm calls this 'sub tile' in his
code). Note, that we've kind of already been doing this with `tCol` taking
values from 0 to 15 for each warp, when loading from `Bs`. Let's revisit
how we load `Bs` in k6:

```cpp
const uint k = BN / TN;  // = 16
...
const uint tCol = threadIdx.x % k;  // [0, 15] within a warp
const uint tRow = threadIdx.x / k;  // [i, i + 1]
...
for (int iTN = 0; iTN < TN; ++iTN) {
  regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];
}
```

And here's a visual representation of accessing `Bs` with a quarter-warp. The
two rows represent a single row of `Bs` wrapped by 32 elements to highlight
what lands on the same banks. Color-coded are the thread-tiles: each
round-corner colored rectangle represents the `TN=8` elements loaded from SMEM
by a single thread in blocks of 4.

![k6 Bs banks, one quarter-warp](assets/k28_bs.svg)

As we've discussed in [k6](#k6), `tCol` indexing into `Bs` always takes the
same range from 0 to 15, resulting in a 2-way bank conflict per quarter-warp.
This only happens because the strided access goes beyond the 32 banks, so let's
just shrink it!

> [!IMPORTANT] Warp tile.
> We define a **warp tile** as a footprint of a single warp in the input arrays.

> [!IMPORTANT] Thread tile.
> We define a **thread tile** as a footprint of the elements accessed in the
> input matrices by a single thread. Thread tile is a subset of the warptile
> elements.

> [!IMPORTANT] Lane tile.
> A 2D arrangement of the threads in one warp. Doesn't match the definitions
> of the thread tile and the warp tile since it's not a footprint.

One way to do it is by expanding the thread tile. We could grow `TN` from 8 to 32 to
compensate for shrinking the `tCol` range. But this is not what we're after here!

We don't want to alter the size of the thread tile. What we want instead is to
split the loads of the `BN/TN=16` `float4`s between multiple warps, so that
inside each warp we only load 4 of those `float4`s.

It means organizing the thread block in a 2D warptile grid. 2D because when we arrange
warp threads in a 8 x 4 tile, a footprint of a single warp is also 2D -- this is what
we call 'warptile' -- and these warptiles pave the entire thread block.

Below's the indexing code for loading `Bs` in this warp-aware fashion. Let's
omit `As` for simplicity.

```cpp
const uint LN = 4;                   // the width of the lane tile
const uint TN = 8;                   // width of the thread tile
const uint WN = LN * TN;             // number of columns in a single warptile
const uint wN = BN / WN;             // how many warptiles we have along N; = 128 / 32 = 4
const uint iWarp = threadIdx.x / 32; // linear warp index
const uint iLane = threadIdx.x % 32; // index of a thread in a warp
const uint wCol = iWarp % wN;        // warptile column
const uint lCol = iLane % LN;        // column of a thread in a lane tile
...
for (int iTN = 0; iTN < TN; ++iTN) {
  regTN[iTN] = Bs[iDot * BN + wCol * WN + lCol * TN + iTN];
}
```

We see that what was `tCol` became now `wCol * LN + lCol`. This extra level of control
over what threads run together as parts of one warp is the whole trick. We now have
a way to explicitly define what each warp reads, thereby avoiding the bank conflicts.

![Bs banks, tCol split across warps](assets/k40_naive_bs.svg)

There's one little adjustment though to arrive at the final warptiling
formulation. What we have right now for `Bs` is the contiguous `iTN` loop,
which after the compiler optimizations for `TN=8` should result in two
`LDS.U.128` loads. If we were to change `TN` to, let's say, 16, we would have
to further shrink the what's-formerly-known-as-`tCol` range to avoid the bank
conflicts: `LN` would become 2 and the lane tile would become 16 x 2. You can see
how this is not ideal: the lane tile shape and the thread tile shape define the memory
access patterns and having them coupled limits the setups we can have.

An answer to that is making the thread tile non-contiguous! Indeed, for the
wide loads we only need the blocks of 4 elements to be contiguous, but these blocks
can be split. The final schema for `Bs` looks like this:

```cpp
const uint LN = 4;                   // the width of the lane tile
const uint TN = 8;                   // width of the thread tile
const uint WN = LN * TN;             // num of columns in a warptile
const uint wN = BN / WN;             // num warptiles in a blocktile
const uint iWarp = threadIdx.x / 32; // linear warp index
const uint iLane = threadIdx.x % 32; // index of a thread in a warp
const uint wCol = iWarp % wN;        // warptile column
const uint lCol = iLane % LN;        // column of a thread in a lane tile

const uint WLS = 4;         // wide load stride for LDS.U.128
const uint ltN = TN / WLS;  // num of lane tiles in a warp tile along N;
...
for (int ltCol = 0; ltCol < ltN; ++ltCol) {
  for (int i = 0; i < WLS; ++i) {
    int col = wCol * WN + ltCol * WLS * LN + lCol * WLS + i;
    regTN[ltCol * WLS + i] = Bs[iDot * BN + col];
  }
}
```

The inner loop `for (int i = 0; i < WLS; ++i) {...}` reads the elements in
blocks of 4 and should be compressed into a single `LDS.U.128` instruction by
the compiler. The outer loop `for (int ltCol = 0; ltCol < ltN; ++ltCol) {...}`
iterates over the contiguous 4-element blocks. Its iterator `ltCol` indexes into
`Bs` with a stride `WLS * LN` to give room for all the columns of the lane tile to load
their `float4`s. This unties our hands for setting `TN` to any multiple of 4.

![k8 Bs banks, strided float4 blocks](assets/k40_bs.svg)

### Metrics analysis

#### Base case: k8

Implementing the ideas above gives us the k8 kernel. The duration compared to
k7 is -9.45% (56.57 ms vs 62.47 ms). We also see that **Stall MIO Throttle** has
sunk to the 7th place in the **Warp State Statistics** leaderboard with a 55%
decrease in the stall cycles (0.64 vs 1.41 for k7):

![k8 warp stalls](assets/k40_warp_stalls.png)

Looking at the **Memory Workload Analysis** we see a 60% decrease in the requests
count (134,217,728 vs 335,544,320), while the number of wavefronts stayed the
same (402653184). An exact drop of 60% is what's expected here: in k7 we loaded
`TM=8` elements of `As` with 2 `LDS.U.128` instructions plus `TN=8` elements of `Bs`
with 8 `LDS.U` instructions, 10 instructions in total, while for k8 it's the same 2
instructions for `As` + another 2 `LDS.U.128` instructions for `Bs`, or 10 vs 4.

The unchanged wavefront count is also expected here. Notice, however, that for the
first time the optimization came not from optimizing the wavefronts, but just
from the instruction counts! This goes in line with what we've discussed before
regarding the MIO pipe optimization.

One more thing to notice is that **Warp Cycles Per Issued Instruction**
slightly increased: 8.41 (+4.20%). Together with the 13.15% total instructions
drop, as reported by the **Instruction Statistics -> Executed Instructions** we
can conclude that the performance improvement stems from having significantly fewer
instructions, each of which is slightly more expensive.

#### Bigger blocktile: k8a

But let's digress a little. Before doing warptiling, Boehm runs the autotuning
kernel to see which metaparameters best fit his hardware. I skipped this step:
it's expensive to run and doesn't teach you much. However, I still wanted to
compare my warptiling implementation to Boehm's to see if they are equivalent.
In effect, this boiled down to increasing the block tile width `BK` from 8 to 16.

It's not the only change that distinguishes k8 from Boehm's k10, but I wanted to
stack them piecemeal, to see what each one buys. Another difference is the
increased thread tile width from 8 to 16, more on it below.

Looking at the metrics, we could also convince ourselves that this change makes
sense. From the k8 warp stalls figure we see that the third place is now
occupied by **Stall Long Scoreboard**, which means stalls on the global memory
access. An easy way we could try to handle this without affecting a lot of
other things is increasing the block tile width `BK`: we issue
more `LDG` instructions to the global memory before each `__syncthreads()`, so we're
able to hide more of the latency.

Let's look at the metrics for k8a. Compared to k8 the duration actually increased
a little: it's at 56.77 ms vs 56.57 ms for k8. So the change didn't translate into
any significant improvement. However, looking at the **Warp State Statistics** we
see that Stall Long Scoreboard and **Stall Barrier** both improved:

![k8a warp stalls](assets/k41_warp_stalls.png)

At the same time, the number of issued instructions (**Instruction Statistics
-> Executed Instructions**) and Warp Cycles Per Issued Instruction stayed
roughly the same: -1.46% and +1.85% respectively, which agrees with the lack of
gains.

Let's note that Stall MIO Throttle is again the top actionable stall. It's only
surpassed by:

- **Stall Not Selected** -- not really a stall, as we've discussed a few times
  at this point
- **Stall Math Pipe Throttle** -- the pipe that should be utilized to the max
- **Stall Wait** -- in our case it's 'waiting for the results from the math
  pipe', so same
- **Selected** -- also not a stall

So again, MIO Throttle is the target.

#### Bitter warptile: k8b {#k8b}

Now let's come back to the two points we've concluded section [k7](#k7) with:

1. The arithmetic intensity: increasing the portion of the matrix C each thread
   owns means less MIO pipe pressure per FFMA. Note, that we're limited here by
   occupancy: at some point we'd run out of registers to issue enough warps
   necessary to hide latency.
2. The number of MIO instructions. Perhaps we could still rearrange the data,
   so that we could use fewer, wide loads, while being bank-conflicts-free?

The second one we addressed with the warptiling idea. Time to address the first.
The change here is something we've mentioned already: it's the second difference
from Boehm's warptiling kernel: increasing the thread tile size.

We already know that increasing the arithmetic intensity is good for this
kernel. The limit is obviously the occupancy: ultimately the more work each
warp does, the fewer warps we can issue, but that relationship is a step function,
so there's some room for improvement within the flat regions.

Concretely, the change is increasing the thread tile width, `TN` from 8 to 16.
The reason this is especially helpful in our case is that in our warptile for every
`WM + WN` elements loaded we do `WM * WN` math operations, so optimizing the arithmetic
intensity is essentially maximizing the area of the warptile divided by its perimeter.
If the area is fixed (or limited by the available registers, let's say), the
smallest perimeter is achieved for a square. So, because our lane tile is 8 x 4,
the warptile is `8 * TM x 4 * TN` so for k8 and k8a it's 64 x 32, and doubling
`TN` makes it square.

Doubling `TM` instead would of course also increase the arithmetic intensity, but
not as much: making the warptile square is the most efficient way to do it.

Kernel `k8b` is exactly this idea: bumping `TN` to 16 to get a warptile that's
twice as large and square at 64 x 64 elements.

Let's now see how it performs. The duration for `k8b` is at 54.32 ms, which is
4.3% faster than `k8a` and almost the same as Boehm's `k10`, which sits at 53.93 ms.

From the **Compute Workload Analysis -> Pipe Utilization** we see that the speedup
roughly matches the increase in the math pipe utilization: it's 84.94% vs 81.41%
for `k8a`, which is a 4.3% improvement (see below, `k8b` - blue, `k8a` -
green).

![k8b pipe utilization](./assets/k42_pipe_utilization.png)

More math pipe utilization was the whole point of increasing the arithmetic
intensity of course.

Can we convince ourselves that a 4.3% improvement here is what's to be expected?
Let's count how many cycles we need at the bare minimum to do the required
maths. The total number of FMAs necessary for the \(4096 \times 4096\)
matrices' SGEMM is \(4096^3 + 4096^2\). We do these [FMAs in
parallel](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions)
of course:

$$
(4096^3 + 4096^2) / (\underbrace{40}_{\text{SMs}} \times \underbrace{64}_{\text{FMA capacity per SM per cycle}}) = 26.85M
$$

This is the absolute minimum number of cycles necessary for the SGEMM kernel to
complete. But the measured number of cycles for `k8a` is 32.7M, giving a delta
of \(32.7 - 26.85 = 5.85M\). Most of these extra cycles have to come from
waiting on the data to arrive: MIO Throttle or the in-flight shared memory
requests.

Now, increasing the warptile size in effect means that instead of having 4 wide
loads (`TM + TN = 8 + 8`) per 64 FMAs (`TM * TN = 8 * 8`) we now have 6
`LDS.U.128` per 128 FMAs, so per single FMA the decrease in `LDS`
instructions is 25%. If we assume that most of the 5.85M non-FMA cycles come
from the shared memory accesses, we'd get the overall speedup of
\(5.85 \cdot 0.25 / 32.7 = 4.5\%\).

Now, could we increase the warptile size even further for even bigger gains? No,
because of the 255 registers / thread
[limitation](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-memory-information-per-compute-capability):
`k8b` uses 167 registers/thread with \(8 \cdot 16 = 128\) registers taken for
accumulating the results of the outer products and doubling the warptile
once more would require at least \(16 \cdot 16 = 256\) registers.

One last thing to say about `k8b`. Looking at the **Warp State
Statistics -> Warp Cycles Per Issued Instruction** we see that it dropped to 6.15
cycles compared to 8.56 for `k8a` - by 28.21%. This might seem like an
improvement but in reality it's not, because for `k8b` the drop in stalls is
caused by the decrease in occupancy: 37% vs 50% for `k8a`. The reason behind this
is very simple: we now have fewer active warps, so naturally they clash less.

## cuBLAS

To finish things off, let's take a look at the metrics for the actual cuBLAS kernel,
to see what the (almost) optimal kernel's metrics look like.
First, its duration is 47.53 ms with an FMA pipe utilization of 96.59%:

![k0 pipes utilization](./assets/k0_pipes_utilization.png)

The total number of cycles for this kernel is 27.37M, which is only
\(27.37 - 26.85 = 0.52M\) cycles above the absolute minimum.

The **Warp State Statistics** section shows that the number of **Warp Cycles
Per Issued Instruction** is at 6.88. It approaches the value for `k8b` (6.15 cycles)
while being at the same occupancy as `k8a` (50%), suggesting that the instructions
are packed for the scheduler in a much more efficient manner.

And the **Warp State** graph for the cuBLAS kernel looks as follows:

![k0 warp stalls](./assets/k0_warp_stalls.png)

**Stall MIO Throttle** on the figure above sits at a mere 0.12 cycles.

Finally, looking at the **Memory Workload Analysis -> Memory Tables** we see that
the number of requests to the shared memory matches that of `k8a` at 135M (vs
100M for `k8b`), but that results in far fewer wavefronts: 269M (vs 403M for
`k8a` and 336M for `k8b`). This suggests two things:

1. The warptile for the cuBLAS kernel is likely the same size as for `k8a` (the
   same number of requests to the shared memory)
2. There's likely some optimization on top resulting in a better memory access pattern.

What techniques does cuBLAS rely on to make its kernel faster? I've analyzed
and annotated the SASS for the cuBLAS kernel with Claude. Here's the important
part:

```asm
// iDot = 3: compute with R96-R103 (A) and R112-R119 (B)
FFMA R1, R96, R112, R1
LDS.U.128 R88, [R76+0x800]     // A for iDot = 4
FFMA R0, R96, R113, R0
FFMA R9, R97, R112, R9
LDS.U.128 R104, [R77+0x440]    // B for iDot = 4
FFMA R8, R97, R113, R8
FFMA R17, R98, R112, R17
LDS.U.128 R92, [R76+0x880]     // A for iDot = 4
FFMA R16, R98, R113, R16
FFMA R25, R99, R112, R25
LDS.U.128 R108, [R77+0x480]    // B for iDot = 4
FFMA R24, R99, R113, R24
// ... 55 more FFMAs, no loads ...
FFMA R6, R96, R119, R6

// iDot = 4: the register sets swap roles
FFMA R1, R88, R104, R1
LDS.U.128 R96, [R76+0xa00]     // A for iDot = 5
```

Two things to notice. First, `FFMA` instructions are interleaved with the `LDS`
ones. I've briefly mentioned earlier the [NVIDIA
doc](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions)
pointing out that on T4 the FMA capacity per SM is at 64 FMAs/cycle. Each SM on
T4 has 4 subprocessors working in parallel, so the supply is \(4 \times 32 =
128\), meaning that each FMA takes 2 cycles to process. So we must make use of
the free cycles to gain efficiency.

Second, to enable such interleaving cuBLAS uses double buffering. Let's look at
the first two instructions for `iDot = 3`:

```asm
FFMA R1, R96, R112, R1
LDS.U.128 R88, [R76+0x800]     // A for iDot = 4
```

For `FFMA` we use registers `R96, R112, R1`, while the `LDS` loads into `R88`.
And then when we start the instructions for `iDot = 4`, the registers swap: we
use `R88, R104, R1` for `FFMA` with the data already preloaded on the previous
iteration, while loading into `R96`.

```asm
FFMA R1, R88, R104, R1
LDS.U.128 R96, [R76+0xa00]     // A for iDot = 5
```

The same double buffering tactic is used for the global memory loads, which I'm
not showing here for brevity.

To conclude, the cuBLAS kernel has the same warptile structure as `k8/k8a`
while being about 16% faster and the gain comes from carefully arranging the
loads so that they don't compete with the FMAs for the scheduler's attention.

## Conclusion

## Numbers

| Kernel            | Duration, ms | Shared load requests | Wavefronts    | Load conflicts | Top stall (cycles of total) | FMA pipe |
| ----------------- | ------------ | -------------------- | ------------- | -------------- | --------------------------- | -------- |
| k1 naive          | 6067         | –                    | –             | –              | LG Throttle 236 of 250.39   | 2.65%    |
| k2 coalesced      | 460          | –                    | –             | –              | LG Throttle 10.4 of 19.38   | 37.41%   |
| k3 shared mem     | 331          | 2,684,354,560        | 3,221,225,472 | 0              | MIO Throttle 26.73 of 41.30 | 13.89%   |
| k4 1D tiling      | 149          | 805,306,368          | 1,342,177,280 | 0              | MIO Throttle 6.05 of 15.66  | 30.91%   |
| k5 2D tiling      | 76.4         | 167,772,160          | 738,197,504   | 301,989,888    | MIO Throttle 3.6 of 10.55   | 61.39%   |
| k6 vectorized     | 70.8         | 134,217,728          | 671,088,640   | 268,435,456    | MIO Throttle 2.35 of 10.44  | 65.47%   |
| k7 bank conflicts | 62.47        | 335,544,320          | 402,653,184   | 0              | Not Selected 1.87 of 8.07   | 74.15%   |

- L1/TEX hit rate: 97.32% (k1), 94.98% (k2)
- Benchmark binary, no profiler: 36 ms (k7), 34 ms (cuBLAS)

## Wavefronts vs requests

_Significance for the kernel performance._

| Kernel | Duration, ms | Wavefronts, M | ms per M wavefronts |
| ------ | ------------ | ------------- | ------------------- |
| k2     | 460.3        | 4295          | 0.107               |
| k3a    | 447.0        | 4295          | 0.104               |
| k3     | 331.0        | 3221          | 0.103               |
| k3b    | 354.2        | 3221          | 0.110               |
| k4     | 148.5        | 1342          | 0.111               |
| k5     | 76.4         | 738           | 0.104               |
| k6     | 70.8         | 671           | 0.106               |
| k7     | 62.5         | 403           | 0.155               |

## References

1. [Boehm's blog post][boehm_post]
2. [Analysis-driven optimization post by NVIDIA](https://developer.nvidia.com/blog/analysis-driven-optimization-preparing-for-analysis-with-nvidia-nsight-compute-part-1/)

[boehm_post]: https://siboehm.com/articles/22/CUDA-MMM
