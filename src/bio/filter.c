#include <args.h>
#include <print.h>
#include <progress.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "io/input.h"
#include "system/os.h"
#include "util/benchmark.h"
#include "util/macros.h"

constexpr u32 WAIT_NONE = 0;
constexpr u32 WAIT_CLOSED = UINT32_MAX;

static float threshold;

enum : u8 { STATE_LOST = 1, STATE_KEPT = 2 };

struct thread_filter {
	struct input in;
	_Atomic u8 *states;
	_Atomic u32 *waiters;
	u32 *next;
	u32 *resume;
	float threshold;
	alignas(64) _Atomic usz cnt;
};

static bool similar(const struct thread_filter *t, u32 j, u32 i)
{
	struct meta m1 = t->in.meta[j];
	struct meta m2 = t->in.meta[i];
	const u8 *restrict s1 = t->in.seqs + m1.off;
	const u8 *restrict s2 = t->in.seqs + m2.off;
	if (LEN_BAD(m1.len) || LEN_BAD(m2.len) || SEQ_BAD(s1) || SEQ_BAD(s2))
		unreachable_release();

	u32 ml = min(m1.len, m2.len);
	u32 matches = 0;
	for (u32 k = 0; k < ml; k++)
		matches += s1[k] == s2[k];
	return (float)matches / (float)ml >= t->threshold;
}

static bool park_j_until_i(struct thread_filter *t, u32 j, u32 i)
{
	t->resume[j] = i;
	u32 head = atomic_load_explicit(&t->waiters[i], memory_order_acquire);
	do {
		if (head == WAIT_CLOSED)
			return false;
		t->next[j] = head;
	} while (!atomic_compare_exchange_weak_explicit(&t->waiters[i], &head,
							j, memory_order_release,
							memory_order_acquire));
	return true;
}

static u8 resolve(struct thread_filter *t, u32 j)
{
	for (u32 i = t->resume[j]; i < j; i++) {
		u8 state = atomic_load_explicit(&t->states[i],
						memory_order_acquire);
		if (state == STATE_LOST || !similar(t, j, i))
			continue;

		if (!state) {
			if (park_j_until_i(t, j, i))
				return 0;
			state = atomic_load_explicit(&t->states[i],
						     memory_order_acquire);
		}
		if (state == STATE_KEPT)
			return STATE_LOST;
	}
	return STATE_KEPT;
}

static void filter_worker(void *p)
{
	struct thread_filter *t = p;
	usz total = t->in.num - 1;
begin:
	usz cur = atomic_fetch_add_explicit(&t->cnt, 1, memory_order_relaxed);
	if (cur >= total)
		return;

	u32 ready = (u32)(cur + 1);
	t->next[ready] = WAIT_NONE;
	while (ready != WAIT_NONE) {
		u32 j = ready;
		ready = t->next[j];

		u8 res = resolve(t, j);
		if (!res)
			continue;

		atomic_store_explicit(&t->states[j], res, memory_order_release);
		progress_add(1);

		u32 w = atomic_exchange_explicit(&t->waiters[j], WAIT_CLOSED,
						 memory_order_acq_rel);
		while (w != WAIT_NONE) {
			u32 after = t->next[w];
			t->next[w] = ready;
			ready = w;
			w = after;
		}
	}
	goto begin;
}

bool filter(struct input *in)
{
	if (threshold <= 0.0f)
		return true;

	u32 num = in->num;
	progress_start(num - 1, THREAD_NUM, 250, "Filtering sequences");
	bench_filter_start();
	_Atomic u8 *states = calloc(num, sizeof(*states));
	_Atomic u32 *waiters = calloc(num, sizeof(*waiters));
	u32 *next = calloc(num, sizeof(*next));
	u32 *resume = calloc(num, sizeof(*resume));
	if (!states || !waiters || !next || !resume) {
		perr("Out of memory during sequence filtering");
		free(resume);
		free(next);
		free(waiters);
		free(states);
		return false;
	}
	atomic_init(&states[0], STATE_KEPT);

	struct thread_filter t = {
		.in = *in,
		.states = states,
		.waiters = waiters,
		.next = next,
		.resume = resume,
		.threshold = threshold,
	};
	atomic_init(&t.cnt, 0);
	parallelize(filter_worker, &t);
	free(resume);
	free(next);
	free(waiters);
	bench_filter_end();
	progress_end(true);
	bench_filter_start();
	in->max = 0;
	in->num = 0;
	for (u32 read = 0, used = 0; read < num; read++) {
		if (atomic_load_explicit(&states[read], memory_order_relaxed) ==
		    STATE_LOST)
			continue;

		struct meta m = in->meta[read];
		if (used != m.off)
			memmove(in->seqs + used, in->seqs + m.off, m.len + 1);
		m.off = used;
		used += m.len + 1;
		in->meta[in->num++] = m;
		in->max = max(in->max, m.len);
	}
	free(states);
	bench_filter_end();

	pinfo("Filtered out %u sequences", num - in->num);
	if (in->num < SEQ_N_MIN) {
		perr("Not enough sequences: %u (min: %u)", in->num, SEQ_N_MIN);
		return false;
	}

	bench_filter_print();
	return true;
}

ARG_PARSE_F(parse_filter, float, , 0.0f <= val && val <= 1.0f,
	    "Filter threshold must be between 0.0 and 1.0")

static void print_filter(void)
{
	if (threshold > 0.0f)
		pinfom("Filter threshold: %.1f%%", threshold * 100.0f);
	else
		pwarnm("Filter: Ignored");
}

ARGS_EXTERN(gap_open, list_matrices);

ARGUMENT(filter_threshold) = {
	.opt = 'f',
	.lopt = "filter",
	.help = "Filter sequences with similarity above threshold [0.0-1.0]",
	.param = "FLOAT",
	.param_req = ARG_PARAM_REQUIRED,
	.dest = &threshold,
	.parse_callback = parse_filter,
	.action_callback = print_filter,
	.action_phase = ARG_CALLBACK_IF_SET,
	.action_order = ARG_ORDER_AFTER(&gap_open),
	.help_order = ARG_ORDER_AFTER(&list_matrices),
};
