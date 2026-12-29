#include "bio/method.h"

#include <args.h>
#include <print.h>
#include <stdlib.h>

#include "util/macros.h"

constexpr u32 TABLE_DIM = 32;
constexpr u32 STRIPE_MAX = 8;
constexpr usz TABLE_BYTES = (SUB_DIM * TABLE_DIM * sizeof(s32) + 63) / 64 * 64;
constexpr s16 W16_SCORE_MIN = INT16_MIN / 2;
constexpr u32 W16_LEN_MAX = 8000;
constexpr u64 W16_PEN_MAX = 16000;
constexpr s32 W08_SCORE_MAX = INT8_MAX;
constexpr s32 W08_LANE_MAX = UINT8_MAX;
constexpr s32 W08_SUM_MAX = UINT16_MAX;
static_assert(SUB_DIM < TABLE_DIM);
static_assert(LANES_08 <= 64);

struct rules {
	enum gap_model gap;
	bool local;
};

struct cell {
	vec h, x;
};

struct region {
	void *table;
	struct cell *edge;
	vec *prof;
};

struct view {
	const u8 *letters;
	usz stride;
	const u32 *idx, *len;
	u32 count, len_min, len_max;
};

struct dp {
	const vec *prof;
	struct cell *edge;
	vec opn, ext, bias;
	vec first, step;
	vec lenm1;
};

struct acc {
	vec best, res;
	vecu even, odd;
};

static void range_sub(s32 *lo, s32 *hi)
{
	*lo = *hi = SUB[0][0];
	for (u32 a = 0; a < SUB_DIM; a++) {
		for (u32 b = 0; b < SUB_DIM; b++) {
			*lo = min(*lo, SUB[a][b]);
			*hi = max(*hi, SUB[a][b]);
		}
	}
}

static s32 bias_local(void)
{
	s32 lo, hi;
	range_sub(&lo, &hi);
	return -min(lo, 0);
}

INLINE bool rules_diff(struct rules R, enum width W)
{
	return W == W08 && !R.local;
}

INLINE s32 rules_opn(struct rules R)
{
	return R.gap == LINEAR ? GAP_PEN : GAP_OPN;
}

INLINE s32 rules_ext(struct rules R)
{
	return R.gap == LINEAR ? GAP_PEN : GAP_EXT;
}

static bool rules_w16(struct rules R, u32 len)
{
	s32 lo, hi;
	range_sub(&lo, &hi);
	u64 up = (u64)max(hi, 0);
	u64 down = (u64) - (int64_t)min(lo, 0);
	u64 ext = (u64)llabs(rules_ext(R));
	u64 pen = max((u64)llabs(rules_opn(R)), ext);
	if (3 * pen + down > W16_PEN_MAX)
		return false;
	if (R.local)
		return (u64)len * up <= INT16_MAX;
	return len <= W16_LEN_MAX &&
	       ((u64)len + 1) * (up + 2 * ext) + pen <= INT16_MAX;
}

static bool rules_w08(struct rules R, u32 len)
{
	s32 lo, hi;
	range_sub(&lo, &hi);
	if (R.local)
		return hi - min(lo, 0) <= W08_SCORE_MAX;

	int64_t opn = -(int64_t)rules_opn(R);
	int64_t ext = -(int64_t)rules_ext(R);
	int64_t top = max(hi + 2 * opn, 2 * opn - 2 * ext);
	if (opn < ext || top > W08_SCORE_MAX)
		return false;
	if (R.gap == AFFINE && lo + opn + ext < 0)
		return false;
	return len <= W08_SUM_MAX / max(top, 1);
}

INLINE vec score_min(enum width W)
{
	if (W == W08)
		return vsplat(W, 0);
	return vsplat(W, W == W32 ? SCORE_MIN : W16_SCORE_MIN);
}

INLINE vec gap_add(enum width W, vec a, vec pen)
{
	if (W != W08)
		return vadd(W, a, pen);
	return vsubs08(a, pen);
}

INLINE vec match_add(enum width W, vec d, vec s, vec bias)
{
	if (W != W08)
		return vadd(W, d, s);
	return vsubs08(vadds08(d, s), bias);
}

INLINE struct region region(void *m, u32 max_len)
{
	struct cell *edge = (struct cell *)(m + TABLE_BYTES);
	return (struct region){
		.table = m,
		.edge = edge,
		.prof = (vec *)(edge + max_len),
	};
}

static usz dp_region(u32 max_len)
{
	return max_len * (sizeof(struct cell) + SUB_DIM * sizeof(vec)) +
	       TABLE_BYTES;
}

static usz dp_region_local(u32 max_len)
{
	return 2 * dp_region(max_len);
}

INLINE void dp_init(struct rules R, enum width W, void *table)
{
	s32 bias, pad;
	if (W == W08) {
		bias = R.local ? bias_local() : -2 * rules_opn(R);
		pad = 0;
	} else {
		bias = R.local ? 0 : -2 * rules_ext(R);
		pad = R.local ? (W == W32 ? SCORE_MIN : W16_SCORE_MIN) : bias;
	}

	for (u32 a = 0; a < SUB_DIM; a++) {
		for (u32 b = 0; b < TABLE_DIM; b++) {
			s32 v = 0;
			if (b < SUB_DIM)
				v = SUB[b][a] + bias;
			else if (b == SUB_DIM)
				v = pad;
			u32 at = a * TABLE_DIM + b;
			if (W == W32)
				((s32 *)table)[at] = v;
			else if (W == W16)
				((s16 *)table)[at] = (s16)v;
			else
				((u8 *)table)[at] = (u8)max(v, 0);
		}
	}
}

INLINE void dp_cell(struct rules R, enum width W, const struct dp *p, vec s,
		    vec *d, vec *h, vec *e, vec *hl, vec *x, vec *best)
{
	vec up = *h, left = *hl;
	if (rules_diff(R, W)) {
		vec z;
		if (R.gap == LINEAR) {
			z = vmax(W, vmax(W, s, left), up);
		} else {
			vec va = vadd(W, up, *e), ub = vadd(W, left, *x);
			z = vmax(W, vmax(W, s, va), ub);
			vec zq = vsub(W, z, p->opn);
			*e = vsub(W, vmax(W, va, zq), zq);
			*x = vsub(W, vmax(W, ub, zq), zq);
		}
		*h = vsub(W, z, left);
		*hl = vsub(W, z, up);
		return;
	}

	vec v = match_add(W, *d, s, p->bias);
	if (R.local) {
		v = vmax(W, vmax(W, v, *e), *x);
		if (W != W08)
			v = vmax(W, v, vsplat(W, 0));
		*best = vmax(W, *best, v);
		vec opn = gap_add(W, v, p->opn);
		*e = vmax(W, gap_add(W, *e, p->ext), opn);
		*x = vmax(W, gap_add(W, *x, p->ext), opn);
	} else if (R.gap == LINEAR) {
		v = vmax(W, vmax(W, v, up), left);
	} else {
		*x = vmax(W, gap_add(W, left, p->opn), *x);
		*e = vmax(W, gap_add(W, up, p->opn), *e);
		v = vmax(W, vmax(W, v, *e), *x);
	}
	*d = up;
	*h = v;
	*hl = v;
}

INLINE void dp_stripe(struct rules R, enum width W, u32 S, u32 c0,
		      const struct dp *p, const struct view *v, const u8 *query,
		      u32 len, struct acc *acc)
{
	bool diff = rules_diff(R, W);
	bool affine = R.gap == AFFINE;
	bool edge_row = !R.local && affine && !diff;
	vec h[STRIPE_MAX], e[STRIPE_MAX];
	vec diag = vsplat(W, 0), top = diag;

	if (edge_row) {
		s32 step = vlane(W, p->step, 0);
		top = vadd(W, p->first, vsplat(W, ((s32)c0 - 1) * step));
		if (c0)
			diag = top;
	}
#pragma GCC unroll 8
	for (u32 k = 0; k < S; k++) {
		e[k] = diff ? vsplat(W, 0) : score_min(W);
		if (edge_row) {
			top = vadd(W, top, p->step);
			h[k] = top;
		} else {
			h[k] = diff && c0 + k ? p->opn : vsplat(W, 0);
		}
	}

	struct cell *restrict edge = p->edge;
	vec best = acc->best;
	for (u32 row = 0; row < len; row++) {
		const vec *restrict prof =
			p->prof + (usz)query[row] * v->len_max + c0;
		vec d = diag;
		vec hl = edge[row].h;
		vec x = {};
		if (R.local || affine)
			x = edge[row].x;
		diag = hl;
#pragma GCC unroll 8
		for (u32 k = 0; k < S; k++)
			dp_cell(R, W, p, prof[k], &d, &h[k], &e[k], &hl, &x,
				&best);
		edge[row].h = hl;
		if (R.local || affine)
			edge[row].x = x;
	}
	acc->best = best;

	if (diff) {
		vecu even = acc->even, odd = acc->odd;
#pragma GCC unroll 8
		for (u32 k = 0; k < S; k++) {
			vec bottom = h[k];
			if (affine) {
				vec code = vload_codes(
					W08, v->letters + (c0 + k) * v->stride);
				bottom = vzero_if08(bottom, code, SUB_DIM);
			}
			vsum08(&even, &odd, bottom);
		}
		acc->even = even;
		acc->odd = odd;
	} else if (!R.local && v->len_min <= c0 + S) {
		vec rel = vsub(W, p->lenm1, vsplat(W, (s32)c0));
#pragma GCC unroll 8
		for (u32 k = 0; k < S; k++)
			acc->res = vor_if_eq(W, acc->res, h[k], rel,
					     vsplat(W, (s32)k));
	}
}

INLINE struct acc dp_pair(struct rules R, enum width W, const struct dp *p,
			  const struct view *v, const u8 *query, u32 len)
{
	if (LEN_BAD(len) || LEN_BAD(v->len_max))
		unreachable_release();

	bool diff = rules_diff(R, W);
	bool edge_col = !R.local && R.gap == AFFINE && !diff;
	vec left = edge_col ? p->first : vsplat(W, 0);
	for (u32 row = 0; row < len; row++) {
		p->edge[row].h = diff && row ? p->opn : left;
		if (edge_col)
			left = vadd(W, left, p->step);
		if (R.local || R.gap == AFFINE)
			p->edge[row].x = diff ? vsplat(W, 0) : score_min(W);
	}

	const u32 S = R.local	      ? 6 :
		      diff	      ? (R.gap == LINEAR ? 6 : 4) :
		      R.gap == LINEAR ? 8 :
					4;
	struct acc acc = {};
	u32 c0 = 0;
	for (; v->len_max - c0 > S; c0 += S)
		dp_stripe(R, W, S, c0, p, v, query, len, &acc);
	switch (v->len_max - c0) {
#define TAIL(n)                                                         \
	case n:                                                         \
		if (n <= S)                                             \
			dp_stripe(R, W, n, c0, p, v, query, len, &acc); \
		break;
		TAIL(1)
		TAIL(2)
		TAIL(3)
		TAIL(4)
		TAIL(5)
		TAIL(6)
		TAIL(7)
		TAIL(8)
#undef TAIL
	default:
		unreachable_release();
	}
	return acc;
}

INLINE struct dp dp_setup(struct rules R, enum width W, const struct batch *b,
			  const struct view *v, const struct region *r)
{
	if (v->count - 1 >= vlanes(W) || b->n_used - 1 >= SUB_DIM)
		unreachable_release();
	if (GAP_PEN > 0 || GAP_OPN > 0 || GAP_EXT > 0)
		unreachable_release();

	usz row_bytes = TABLE_DIM * (VBYTES / vlanes(W));
	for (usz col = 0; col < v->len_max; col++) {
		vec code = vload_codes(W, v->letters + col * v->stride);
		for (u32 u = 0; u < b->n_used; u++) {
			usz a = b->used[u];
			r->prof[a * v->len_max + col] =
				vlookup(W, r->table + a * row_bytes, code);
		}
	}

	struct dp p = { .prof = r->prof, .edge = r->edge };
	s32 opn = rules_opn(R);
	if (rules_diff(R, W)) {
		p.opn = vsplat(W, rules_ext(R) - opn);
	} else if (R.local && W == W08) {
		p.bias = vsplat(W, bias_local());
		p.opn = vsplat(W, min(-opn, W08_LANE_MAX));
		p.ext = vsplat(W, min(-GAP_EXT, W08_LANE_MAX));
	} else if (R.local) {
		p.opn = vsplat(W, opn);
		p.ext = vsplat(W, GAP_EXT);
	} else {
		if (R.gap == AFFINE) {
			s32 o = GAP_OPN, x = GAP_EXT;
			p.opn = vsplat(W, o - x);
			p.first = vsplat(W, max(o, SCORE_MIN + x) - x);
			p.step = vsplat(W, max(o, x) - x);
		}
		vec lens = {};
		for (u32 l = 0; l < v->count; l++)
			vlane_set(W, &lens, l, (s32)v->len[l]);
		p.lenm1 = vsub(W, lens, vsplat(W, 1));
	}
	return p;
}

INLINE void dp_scores(struct rules R, enum width W, const struct batch *b,
		      const struct view *v, const struct dp *p, u32 j,
		      s32 *restrict score)
{
	struct meta m = b->in->meta[j];
	struct acc acc = dp_pair(R, W, p, v, b->in->seqs + m.off, m.len);
	s32 opn = rules_opn(R), ext = rules_ext(R);
	if (rules_diff(R, W)) {
		u16 half[2][VBYTES / 2], lane[VBYTES];
		memcpy(half[0], &acc.even, sizeof(acc.even));
		memcpy(half[1], &acc.odd, sizeof(acc.odd));
		for (u32 l = 0; l < VBYTES / 2; l++) {
			lane[2 * l] = half[0][l];
			lane[2 * l + 1] = half[1][l];
		}
		s32 base = ext * (s32)m.len - (ext - opn);
		for (u32 l = 0; l < VBYTES; l++)
			score[l] = lane[l] + base + opn * (s32)v->len[l];
		return;
	}

	if (R.local && W == W08) {
		u8 best[VBYTES];
		memcpy(best, &acc.best, sizeof(best));
		for (u32 l = 0; l < VBYTES; l++)
			score[l] = best[l];
		return;
	}

	for (u32 l = 0; l < v->count; l++)
		score[l] = R.local ?
				   vlane(W, acc.best, l) :
				   vlane(W, acc.res, l) +
					   ext * ((s32)m.len + (s32)v->len[l]);
}

INLINE void dp_rerun(struct rules R, enum width W, const struct batch *b,
		     const struct view *v, u32 j, void *m, u64 over, s32 *score)
{
	u64 chunk = ((u64)1 << vlanes(W)) - 1;
	struct region r = region(m, b->in->max);
	dp_init(R, W, r.table);
	for (u32 l0 = 0; l0 < v->count; l0 += vlanes(W)) {
		if (!(over >> l0 & chunk))
			continue;
		struct view s = *v;
		s.letters += l0;
		s.idx += l0;
		s.len += l0;
		s.count = min(v->count - l0, vlanes(W));
		s.len_min = s.len[0];
		s.len_max = s.len[s.count - 1];
		struct dp p = dp_setup(R, W, b, &s, &r);
		dp_scores(R, W, b, &s, &p, j, score + l0);
	}
}

[[gnu::noinline, gnu::cold]]
static void dp_overflow(struct rules R, const struct batch *b,
			const struct view *v, u32 j, void *m, u64 over,
			s32 *score)
{
	if (rules_w16(R, min(b->in->meta[j].len, v->len_max)))
		dp_rerun(R, W16, b, v, j, m, over, score);
	else
		dp_rerun(R, W32, b, v, j, m, over, score);
}

INLINE void dp_run(struct rules R, enum width W, const struct batch *b,
		   const struct group *g, void *m)
{
	struct region r = region(m, b->in->max);
	const struct view v = {
		.letters = b->letters + g->off,
		.stride = vlanes(W),
		.idx = g->idx,
		.len = g->len,
		.count = g->count,
		.len_min = g->len_min,
		.len_max = g->len_max,
	};
	const struct dp p = dp_setup(R, W, b, &v, &r);
	s32 lim = R.local && W == W08 ? W08_LANE_MAX - vlane(W, p.bias, 0) : 0;

	for (u32 q = 0; q < b->n; q++) {
		u32 j = b->lo + q;
		if (g->idx_min >= j)
			continue;
		s32 score[LANES_08];
		dp_scores(R, W, b, &v, &p, j, score);

		if (R.local && W == W08) {
			u64 over = 0;
			for (u32 l = 0; l < v.count; l++)
				over |= (u64)(score[l] >= lim) << l;
			if (over)
				dp_overflow(R, b, &v, j,
					    m + dp_region(b->in->max), over,
					    score);
		}

		if (!b->matrix)
			continue;
		s32 *restrict row = b->matrix + alignments((u64)j);
		for (u32 l = 0; l < v.count; l++)
			if (v.idx[l] < j)
				row[v.idx[l]] = score[l];
	}
}

#define DP_KERNEL(ID, W, GAP, LOCAL)                                          \
	static void ID##W##_init(void *m)                                     \
	{                                                                     \
		dp_init((struct rules){ GAP, LOCAL }, W, m);                  \
	}                                                                     \
	[[gnu::hot]]                                                          \
	static void ID##W##_run(const struct batch *b, const struct group *g, \
				void *m)                                      \
	{                                                                     \
		dp_run((struct rules){ GAP, LOCAL }, W, b, g, m);             \
	}

#define KERNEL(ID, W) \
	*lanes = vlanes(W), ((struct kernel){ ID##W##_init, ID##W##_run })

#define DP_ALIGNER(ID, NAME, GAP, LOCAL, VALIDATE)                           \
	DP_KERNEL(ID, W32, GAP, LOCAL)                                       \
	DP_KERNEL(ID, W16, GAP, LOCAL)                                       \
	DP_KERNEL(ID, W08, GAP, LOCAL)                                       \
	static struct kernel ID##_kernel(u32 max_len, usz *lanes)            \
	{                                                                    \
		struct rules R = { GAP, LOCAL };                             \
		if (rules_w08(R, max_len))                                   \
			return KERNEL(ID, W08);                              \
		if (rules_w16(R, max_len))                                   \
			return KERNEL(ID, W16);                              \
		return KERNEL(ID, W32);                                      \
	}                                                                    \
	ALIGNER_REGISTER(ID, .name = NAME, .arg = #ID,                       \
			 .gpu_kernel = "kernel_" #ID, .gap = GAP,            \
			 .kernel = ID##_kernel,                              \
			 .memory_size = LOCAL ? dp_region_local : dp_region, \
			 .validate = VALIDATE)

static struct arg_callback validate_ga(void)
{
	const struct aligner *nw = aligner_find("nw");
	if (GAP_OPN != GAP_EXT || !nw ||
	    !print_Yn("Equal affine gaps found, switch to Needleman-Wunsch?"))
		return ARG_VALID();
	GAP_PEN = GAP_OPN;
	GAP_OPN = 0;
	GAP_EXT = 0;
	ALIGNER = nw;
	return ARG_VALID();
}

DP_ALIGNER(nw, "Needleman-Wunsch", LINEAR, false, nullptr)
DP_ALIGNER(ga, "Gotoh", AFFINE, false, validate_ga)
DP_ALIGNER(sw, "Smith-Waterman", AFFINE, true, nullptr)
