#include "bio/method.h"

#include <args.h>
#include <print.h>
#include <string.h>

#include "util/macros.h"

constexpr uhz TABLE_DIM = 32;

enum method { nw, ga, sw };

struct cell {
	vec h, x;
};

struct celln {
	vecn h, x;
};

static inline shz edge_score(enum method M, uhz n)
{
	if (!n || M == sw)
		return 0;
	if (M == nw)
		return (shz)n * GAP_PEN;
	return max(GAP_OPN, SCORE_MIN + GAP_EXT) +
	       (shz)(n - 1) * max(GAP_OPN, GAP_EXT);
}

static inline shz edge_tr(enum method M, uhz n, shz c)
{
	if (M != ga)
		return 0;
	return edge_score(M, n) - c * (shz)n;
}

#define STRIPE(S)                                                          \
	do {                                                               \
		K(stripe)(M, S, s1, l1, prof, cols, edge, c0, c, opn, ext, \
			  &best, &res, lenm1,                              \
			  M != sw && g->lmin <= c0 + (S) && cols > c0);    \
		c0 += (S);                                                 \
	} while (0)

#define KERNELS(K_T, K_VEC, K_CODE, K_CELL, K_LANES, K_MIN)                    \
	static inline K_VEC K(splat)(K_T x)                                    \
	{                                                                      \
		return (K_VEC){} + x;                                          \
	}                                                                      \
	static inline K_VEC K(vmax)(K_VEC a, K_VEC b)                          \
	{                                                                      \
		K_VEC m = a > b;                                               \
		return (a & m) | (b & ~m);                                     \
	}                                                                      \
	static inline K_VEC K(lookup)(const K_T *row, K_VEC idx)               \
	{                                                                      \
		K_VEC v = {};                                                  \
		for (uhz l = 0; l < K_LANES; l++)                              \
			v[l] = row[idx[l]];                                    \
		return v;                                                      \
	}                                                                      \
	[[gnu::always_inline]]                                                 \
	static inline void K(stripe)(                                          \
		enum method M, uhz S, const u8 *restrict s1, uhz l1,           \
		const K_VEC *restrict prof, usz stride, K_CELL *restrict edge, \
		uhz c0, shz c, K_VEC opn, K_VEC ext, K_VEC *restrict best,     \
		K_VEC *restrict res, K_VEC lenm1, bool capture)                \
	{                                                                      \
		K_VEC h[8], e[8];                                              \
		for (uhz k = 0; k < S; k++) {                                  \
			h[k] = K(splat)((K_T)edge_tr(M, c0 + k + 1, c));       \
			e[k] = K(splat)(K_MIN);                                \
		}                                                              \
		K_VEC b = *best;                                               \
		K_VEC diag = K(splat)((K_T)edge_tr(M, c0, c));                 \
		for (uhz row = 0; row < l1; row++) {                           \
			const K_VEC *restrict pr =                             \
				prof + (usz)s1[row] * stride + c0;             \
			K_VEC d = diag;                                        \
			K_VEC hl = edge[row].h;                                \
			K_VEC x = {};                                          \
			if (M != nw)                                           \
				x = edge[row].x;                               \
			diag = hl;                                             \
			for (uhz k = 0; k < S; k++) {                          \
				K_VEC up = h[k];                               \
				K_VEC v = d + pr[k];                           \
				if (M == nw) {                                 \
					v = K(vmax)(K(vmax)(v, up), hl);       \
				} else if (M == ga) {                          \
					x = K(vmax)(hl + opn, x);              \
					e[k] = K(vmax)(up + opn, e[k]);        \
					v = K(vmax)(K(vmax)(v, e[k]), x);      \
				} else {                                       \
					x = K(vmax)(hl + opn, x + ext);        \
					e[k] = K(vmax)(up + opn, e[k] + ext);  \
					v = K(vmax)(K(vmax)(v, e[k]), x);      \
					v = K(vmax)(v, K(splat)(0));           \
					b = K(vmax)(b, v);                     \
				}                                              \
				d = up;                                        \
				h[k] = v;                                      \
				hl = v;                                        \
			}                                                      \
			edge[row].h = hl;                                      \
			if (M != nw)                                           \
				edge[row].x = x;                               \
		}                                                              \
		*best = b;                                                     \
		if (capture) {                                                 \
			K_VEC rel = lenm1 - K(splat)((K_T)c0);                 \
			for (uhz k = 0; k < S; k++)                            \
				*res |= h[k] & (rel == K(splat)((K_T)k));      \
		}                                                              \
	}                                                                      \
	[[gnu::hot]]                                                           \
	static inline void K(                                                  \
		align)(enum method M, struct input in, struct groups groups,   \
		       uhz lo, uhz n, K_CELL *restrict edge,                   \
		       K_VEC *restrict prof, shz *restrict scores)             \
	{                                                                      \
		shz c = M == nw ? GAP_PEN : M == ga ? GAP_EXT : 0;             \
		shz bias = -2 * c;                                             \
		K_VEC opn = K(splat)((K_T)(M == nw ? 0 :                       \
					   M == ga ? GAP_OPN - GAP_EXT :       \
						     GAP_OPN));                \
		K_VEC ext = K(splat)((K_T)(M == sw ? GAP_EXT : 0));            \
		alignas(64) K_T table[SUB_DIM][TABLE_DIM] = {};                \
		for (uhz a = 0; a < SUB_DIM; a++) {                            \
			for (uhz b = 0; b < SUB_DIM; b++)                      \
				table[a][b] = (K_T)((M == nw ? SUB[b][a] :     \
							       SUB[a][b]) +    \
						    bias);                     \
			table[a][SUB_DIM] = M == sw ? K_MIN : (K_T)bias;       \
		}                                                              \
		u8 used[SUB_DIM];                                              \
		uhz n_used = 0;                                                \
		bool seen[SUB_DIM] = {};                                       \
		for (uhz q = 0; q < n; q++) {                                  \
			struct meta m = in.meta[lo + q];                       \
			for (uhz row = 0; row < m.len; row++) {                \
				u8 a = in.seqs[(usz)m.off + row];              \
				if (!seen[a]) {                                \
					seen[a] = true;                        \
					used[n_used++] = a;                    \
				}                                              \
			}                                                      \
		}                                                              \
		uhz end = lo + n - 1;                                          \
		for (usz k = 0; k < groups.num; k++) {                         \
			const struct group *g = &groups.list[k];               \
			if (g->min >= end)                                     \
				continue;                                      \
			uhz cols = g->cols;                                    \
			const u8 *restrict letters = groups.letters + g->off;  \
			for (uhz col = 0; col < cols; col++) {                 \
				K_CODE bytes;                                  \
				memcpy(&bytes, letters + (usz)col * K_LANES,   \
				       sizeof(bytes));                         \
				K_VEC code =                                   \
					__builtin_convertvector(bytes, K_VEC); \
				for (uhz u = 0; u < n_used; u++)               \
					prof[(usz)used[u] * cols + col] = K(   \
						lookup)(table[used[u]], code); \
			}                                                      \
			K_VEC lenv = {};                                       \
			for (uhz l = 0; l < g->count; l++)                     \
				lenv[l] = (K_T)g->len[l];                      \
			K_VEC lenm1 = lenv - K(splat)(1);                      \
			K_VEC lenc = lenv * K(splat)((K_T)c);                  \
			for (uhz q = 0; q < n; q++) {                          \
				uhz j = lo + q;                                \
				if (g->min >= j)                               \
					continue;                              \
				struct meta m1 = in.meta[j];                   \
				const u8 *restrict s1 = in.seqs + m1.off;      \
				uhz l1 = m1.len;                               \
				for (uhz row = 0; row < l1; row++) {           \
					edge[row].h = K(splat)(                \
						(K_T)edge_tr(M, row + 1, c));  \
					if (M != nw)                           \
						edge[row].x = K(splat)(K_MIN); \
				}                                              \
				K_VEC best = {}, res = {};                     \
				uhz c0 = 0;                                    \
				if (M == nw) {                                 \
					while (cols - c0 >= 8)                 \
						STRIPE(8);                     \
					if (cols - c0 >= 4)                    \
						STRIPE(4);                     \
				} else {                                       \
					while (cols - c0 >= 4)                 \
						STRIPE(4);                     \
				}                                              \
				if (cols - c0 >= 2)                            \
					STRIPE(2);                             \
				if (cols - c0 >= 1)                            \
					STRIPE(1);                             \
				K_VEC out = best;                              \
				if (M != sw)                                   \
					out = res + lenc +                     \
					      K(splat)((K_T)(c * (shz)l1));    \
				shz *restrict row = scores + (usz)q * in.num;  \
				for (uhz l = 0; l < g->count; l++)             \
					row[g->idx[l]] = out[l];               \
			}                                                      \
		}                                                              \
	}                                                                      \
	[[gnu::hot]]                                                           \
	static void K(align_nw)(struct input in, struct groups groups, uhz lo, \
				uhz n, void *restrict edge,                    \
				void *restrict prof, shz *scores)              \
	{                                                                      \
		K(align)(nw, in, groups, lo, n, edge, prof, scores);           \
	}                                                                      \
	[[gnu::hot]]                                                           \
	static void K(align_ga)(struct input in, struct groups groups, uhz lo, \
				uhz n, void *restrict edge,                    \
				void *restrict prof, shz *scores)              \
	{                                                                      \
		K(align)(ga, in, groups, lo, n, edge, prof, scores);           \
	}                                                                      \
	[[gnu::hot]]                                                           \
	static void K(align_sw)(struct input in, struct groups groups, uhz lo, \
				uhz n, void *restrict edge,                    \
				void *restrict prof, shz *scores)              \
	{                                                                      \
		K(align)(sw, in, groups, lo, n, edge, prof, scores);           \
	}

#define K(name) name
KERNELS(shz, vec, vec_code, struct cell, LANES, SCORE_MIN)
#undef K

#if HAVE_NARROW
#define K(name) name##16
KERNELS(snz, vecn, vecn_code, struct celln, LANES_N, SCORE_MIN_N)
#undef K
#endif

ALIGN_REGISTER("Needleman-Wunsch", nw, GAP_LINEAR);
ALIGN_REGISTER("Gotoh", ga, GAP_AFFINE);
ALIGN_REGISTER("Smith-Waterman", sw, GAP_AFFINE);

struct arg_callback validate_ga(void)
{
	if (GAP_OPN != GAP_EXT)
		return ARG_VALID();
	auto a = __start_methods;
	for (; a->method != align_nw; a++) {
		if (a == __stop_methods)
			return ARG_VALID();
	}
	if (!print_Yn("Equal affine gaps found, switch to Needleman-Wunsch?"))
		return ARG_VALID();
	GAP_PEN = GAP_OPN;
	GAP_OPN = 0;
	GAP_EXT = 0;
	ALIGN = a;
	return ARG_VALID();
}
