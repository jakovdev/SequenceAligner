#include "bio/align.h"

#include <args.h>
#include <print.h>
#include <progress.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "bio/method.h"
#include "io/input.h"
#include "io/output.h"
#include "system/os.h"
#include "util/benchmark.h"
#include "util/macros.h"

constexpr uhz QUERY_MIN = 32;
constexpr uhz QUERY_MAX = 128;

shz GAP_PEN;
shz GAP_OPN;
shz GAP_EXT;

const struct methods *ALIGN;

struct thread_align {
	struct input in;
	struct groups groups;
	struct output out;
	align_fn method;
	uhz queries;
	_Atomic bool oom;
	alignas(64) _Atomic usz cnt;
};

static void align_worker(void *p)
{
	struct thread_align *t = p;
	usz num = t->in.num;
	usz queries = t->queries;
	usz rows = num - 1;
	usz blocks = (rows + queries - 1) / queries;
	void *edge = alloc_cl(VBYTES * t->in.max * 2);
	void *prof = alloc_cl(VBYTES * t->in.max * SUB_DIM);
	shz *scores = alloc_cl(byteof(scores, num * queries));
	if (!edge || !prof || !scores)
		atomic_store_explicit(&t->oom, true, memory_order_relaxed);
begin:
	if (atomic_load_explicit(&t->oom, memory_order_relaxed))
		goto oom_worker;
	usz cur = atomic_fetch_add_explicit(&t->cnt, 1, memory_order_relaxed);
	if (cur >= blocks)
		goto oom_worker;

	usz hi = num - cur * queries;
	usz lo = hi > queries ? hi - queries : 1;
	t->method(t->in, t->groups, lo, hi - lo, edge, prof, scores);
	output_fill(t->out, scores, lo, hi, num);
	progress_add((lo + hi - 1) * (hi - lo) / 2);
	goto begin;
oom_worker:
	free_al(scores);
	free_al(prof);
	free_al(edge);
}

bool align_cpu(struct input in, struct output out)
{
	bench_align_start();
	bool success = false;
	bool narrow = false;
	if (HAVE_NARROW && ALIGN->method16 && in.max <= 8000) {
		usz m = 0;
		for (uhz a = 0; a < SUB_DIM; a++) {
			for (uhz b = 0; b < SUB_DIM; b++)
				m = max(m, (usz)llabs(SUB[a][b]));
		}
		usz p = ALIGN->gap == GAP_AFFINE ? max(GAP_OPN, GAP_EXT) :
						   GAP_PEN;
		narrow = (2 * (usz)in.max + 2) * (max(m, p) + 2 * p) <= 16000;
	}

	usz csize;
	u8 *codes = sequences_encode(in, &csize);
	if (!codes)
		goto oom_codes;
	in.seqs = codes;

	usz num = in.num;
	usz lanes = narrow ? LANES_N : LANES;
	struct groups groups = {};
	groups.lanes = (uhz)lanes;
	groups.num = (num + lanes - 1) / lanes;
	groups.list = calloc(groups.num, sizeof(*groups.list));
	if (!groups.list)
		goto oom_codes;

	usz window = num / 16;
	window = min(max(window, WINDOW_MIN), WINDOW_MAX);
	window &= ~(lanes - 1);
	u64 keys[WINDOW_MAX];
	for (usz base = 0; base < num; base += window) {
		usz n = min(num - base, window);
		window_sort(in.meta, base, n, keys);
		for (usz k = 0; k < n; k++) {
			struct group *g = &groups.list[(base + k) / lanes];
			uhz i = (uhz)keys[k];
			uhz len = in.meta[i].len;
			uhz lane = g->count++;
			g->idx[lane] = i;
			g->len[lane] = len;
			if (!lane || i < g->min)
				g->min = i;
			if (!lane)
				g->lmin = len;
			g->cols = len;
		}
	}

	usz bytes = 0;
	for (usz n = 0; n < groups.num; n++) {
		groups.list[n].off = bytes;
		bytes += (usz)groups.list[n].cols * lanes;
	}

	groups.letters = malloc(bytes);
	if (!groups.letters)
		goto oom_groups_list;
	memset(groups.letters, SUB_DIM, bytes);

	for (usz n = 0; n < groups.num; n++) {
		const struct group *g = &groups.list[n];
		u8 *dst = groups.letters + g->off;
		for (uhz l = 0; l < g->count; l++) {
			const u8 *src = in.seqs + in.meta[g->idx[l]].off;
			for (usz c = 0; c < g->len[l]; c++)
				dst[c * lanes + l] = src[c];
		}
	}

	usz queries = ((usz)in.num - 1) / ((usz)THREAD_NUM * 8);
	struct thread_align t = {
		.in = in,
		.groups = groups,
		.out = out,
		.method = narrow ? ALIGN->method16 : ALIGN->method,
		.queries = min(max(queries, QUERY_MIN), QUERY_MAX),
	};
	atomic_init(&t.oom, false);
	atomic_init(&t.cnt, 0);

	bench_align_end();
	usz alignments = alignments((usz)in.num);
	pinfo("Performing %zu pairwise alignments", alignments);
	progress_start(alignments, THREAD_NUM, "Aligning sequences");
	bench_align_start();
	parallelize(align_worker, &t);
	bench_align_end();
	success = !atomic_load(&t.oom);
	progress_end(success);
	free(groups.letters);
oom_groups_list:
	free(groups.list);
oom_codes:
	free(codes);
	success ? bench_align_print() : perr("Out of memory for Alignment");
	return success;
}

static struct arg_callback parse_align(const char *str, void *)
{
	for (ALIGN = __start_methods; ALIGN < __stop_methods; ALIGN++) {
		if (strcasecmp(str, ALIGN->arg) == 0 ||
		    strcasecmp(str, ALIGN->name) == 0)
			return ARG_VALID();
	}
	ALIGN = nullptr;
	return ARG_INVALID("Invalid alignment method");
}

static struct arg_callback validate_align(void)
{
	return ALIGN->validate ? ALIGN->validate() : ARG_VALID();
}

static void print_align(void)
{
	pinfom("Method: %s", ALIGN->name);
}

static char help[512];

[[gnu::constructor]]
static void build_help_strings(void)
{
	snprintf(help, sizeof(help), "Alignment method\n");
	for (auto m = __start_methods; m < __stop_methods; m++) {
		usz len = strlen(help);
		snprintf(help + len, sizeof(help) - len, "  %s: %s\n", m->name,
			 m->arg);
	}
}

ARGS_EXTERN(substitution_matrix, gap_penalty);

ARGUMENT(align_method) = {
	.opt = 'a',
	.lopt = "align",
	.help = help,
	.param = "METHOD",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.parse_callback = parse_align,
	.validate_callback = validate_align,
	.validate_phase = ARG_CALLBACK_IF_SET,
	.validate_order = ARG_ORDER_AFTER(&gap_penalty),
	.action_callback = print_align,
	.action_order = ARG_ORDER_AFTER(&substitution_matrix),
	.help_order = ARG_ORDER_AFTER(&substitution_matrix),
};

ARG_PARSE_L(parse_gap_value, 10, shz, -(shz), 0 <= val && val <= SHZ_MAX,
	    "Gap values must be positive integers")

static struct arg_callback validate_gap_pen(void)
{
	if (ALIGN->gap == GAP_LINEAR)
		return ARG_VALID();
	return ARG_INVALID("Gap penalty cannot be set for non-linear methods");
}

static struct arg_callback validate_gap_affine(void)
{
	if (ALIGN->gap == GAP_AFFINE)
		return ARG_VALID();
	return ARG_INVALID("Affine gaps cannot be set for non-affine methods");
}

static void print_gap_value(void)
{
	if (ALIGN->gap == GAP_LINEAR)
		pinfom("Gap penalty: %d", GAP_PEN);
	else if (ALIGN->gap == GAP_AFFINE)
		pinfom("Gap open: %d, extend: %d", GAP_OPN, GAP_EXT);
}

ARGS_DECLARE(gap_open, gap_extend);

ARGUMENT(gap_penalty) = {
	.opt = 'p',
	.lopt = "gap-penalty",
	.help = "Linear gap penalty",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.dest = &GAP_PEN,
	.parse_callback = parse_gap_value,
	.validate_callback = validate_gap_pen,
	.validate_phase = ARG_CALLBACK_IF_SET,
	.validate_order = ARG_ORDER_AFTER(&gap_open),
	.action_callback = print_gap_value,
	.action_order = ARG_ORDER_AFTER(&align_method),
	.help_order = ARG_ORDER_AFTER(&align_method),
	ARG_DEPENDS(&align_method),
	ARG_CONFLICTS(&gap_open, &gap_extend),
};

ARGUMENT(gap_open) = {
	.opt = 's',
	.lopt = "gap-open",
	.help = "Affine gap open penalty",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.dest = &GAP_OPN,
	.parse_callback = parse_gap_value,
	.validate_callback = validate_gap_affine,
	.validate_phase = ARG_CALLBACK_IF_SET,
	.validate_order = ARG_ORDER_AFTER(&substitution_matrix),
	.help_order = ARG_ORDER_AFTER(&gap_penalty),
	ARG_DEPENDS(&align_method),
	ARG_CONFLICTS(&gap_penalty),
};

ARGUMENT(gap_extend) = {
	.opt = 'e',
	.lopt = "gap-extend",
	.help = "Affine gap extend penalty",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.dest = &GAP_EXT,
	.parse_callback = parse_gap_value,
	ARG_DEPENDS(&align_method),
	ARG_CONFLICTS(&gap_penalty),
};
