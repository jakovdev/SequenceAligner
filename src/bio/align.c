#include "bio/align.h"

#include <print.h>
#include <progress.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "bio/method.h"
#include "io/input.h"
#include "io/output.h"
#include "system/os.h"
#include "util/benchmark.h"
#include "util/macros.h"

constexpr u32 QUERY_MIN = 32;
constexpr u32 QUERY_MAX = 1024;
static_assert(WINDOW_MIN >= LANES_08);

struct groups {
	struct group *list;
	u8 *letters;
	usz num;
};

struct thread_align {
	struct input in;
	struct groups groups;
	s32 *matrix;
	usz memory_size;
	struct kernel kernel;
	usz queries, blocks;
	_Atomic bool oom;
	alignas(64) _Atomic usz cnt;
};

static void align_worker(void *p)
{
	struct thread_align *t = p;
	usz num = t->in.num;
	usz queries = t->queries;
	usz blocks = t->blocks;
	void *memory = alloc_cl(t->memory_size);
	if (!memory) {
		atomic_store_explicit(&t->oom, true, memory_order_relaxed);
		goto done;
	}
	if (t->kernel.init)
		t->kernel.init(memory);

	struct batch batch = {
		.in = &t->in,
		.letters = t->groups.letters,
		.matrix = t->matrix,
	};
next_block:
	if (atomic_load_explicit(&t->oom, memory_order_relaxed))
		goto done;
	usz cur = atomic_fetch_add_explicit(&t->cnt, 1, memory_order_relaxed);
	if (cur >= blocks)
		goto done;

	usz hi = num - cur * queries;
	usz lo = hi > queries ? hi - queries : 1;
	batch.lo = (u32)lo;
	batch.n = (u32)(hi - lo);
	bool seen[SUB_DIM] = {};
	batch.n_used = 0;
	for (u32 q = 0; q < batch.n; q++) {
		struct meta m = batch.in->meta[batch.lo + q];
		const u8 *seq = batch.in->seqs + m.off;
		if (LEN_BAD(m.len))
			unreachable_release();
		for (u32 row = 0; row < m.len; row++) {
			u8 a = seq[row];
			if (a >= SUB_DIM)
				unreachable_release();
			if (!seen[a]) {
				seen[a] = true;
				batch.used[batch.n_used++] = a;
			}
		}
	}
	for (usz k = 0; k < t->groups.num; k++) {
		const struct group *g = &t->groups.list[k];
		if (g->idx_min < hi - 1)
			t->kernel.run(&batch, g, memory);
	}
	progress_add(pair_count(hi) - pair_count(lo));
	goto next_block;
done:
	free_al(memory);
}

bool align_cpu(struct input in, struct output out)
{
	bench_align_start();
	bool success = false;
	u8 *codes = sequences_encode(in, nullptr);
	if (!codes)
		goto oom_codes;
	in.seqs = codes;

	usz num = in.num;
	usz lanes;
	struct kernel kernel = ALIGNER->kernel(in.max, &lanes);
	struct groups groups = {};
	groups.num = (num + lanes - 1) / lanes;
	groups.list = calloc(groups.num, sizeof(*groups.list));
	if (!groups.list)
		goto oom_codes;

	u32 window = num / 16;
	window = min(max(window, WINDOW_MIN), WINDOW_MAX);
	window &= ~(lanes - 1);
	u64 keys[WINDOW_MAX];
	for (usz base = 0; base < num; base += window) {
		usz n = min(num - base, window);
		window_sort(in.meta, base, n, keys);
		for (usz k = 0; k < n; k++) {
			struct group *g = &groups.list[(base + k) / lanes];
			u32 i = (u32)keys[k];
			u32 len = in.meta[i].len;
			u32 lane = g->count++;
			g->idx[lane] = i;
			g->len[lane] = len;
			if (!lane || i < g->idx_min)
				g->idx_min = i;
			if (!lane)
				g->len_min = len;
			g->len_max = len;
		}
	}

	usz bytes = 0;
	for (usz n = 0; n < groups.num; n++) {
		groups.list[n].off = bytes;
		bytes += (usz)groups.list[n].len_max * lanes;
	}

	groups.letters = alloc_cl(bytes);
	if (!groups.letters)
		goto oom_groups_list;
	memset(groups.letters, SUB_DIM, bytes);

	for (usz n = 0; n < groups.num; n++) {
		const struct group *g = &groups.list[n];
		u8 *dst = groups.letters + g->off;
		for (u32 l = 0; l < g->count; l++) {
			const u8 *src = in.seqs + in.meta[g->idx[l]].off;
			for (usz c = 0; c < g->len[l]; c++)
				dst[c * lanes + l] = src[c];
		}
	}

	usz queries = (num - 1) / ((usz)THREAD_NUM * 8);
	queries = min(max(queries, QUERY_MIN), QUERY_MAX);
	usz blocks = (num - 1 + queries - 1) / queries;
	struct thread_align t = {
		.in = in,
		.groups = groups,
		.matrix = out.matrix,
		.kernel = kernel,
		.memory_size = ALIGNER->memory_size(in.max),
		.queries = queries,
		.blocks = blocks,
	};
	atomic_init(&t.oom, false);
	atomic_init(&t.cnt, 0);

	bench_align_end();
	usz alignments = pair_count(num);
	pverb("Running %d threads with:", THREAD_NUM);
	pverbl("%zu lanes, %zu groups, %zu queries, %zu blocks", lanes,
	       groups.num, queries, blocks);
	pinfo("Performing %zu pairwise alignments", alignments);
	progress_start(alignments, THREAD_NUM, 250, "Aligning sequences");
	bench_align_start();
	parallelize(align_worker, &t);
	bench_align_end();
	success = !atomic_load(&t.oom);
	progress_end(success);
	free_al(groups.letters);
oom_groups_list:
	free(groups.list);
oom_codes:
	free(codes);
	if (success)
		bench_align_print();
	else
		perr("Out of memory for Alignment");
	return success;
}
