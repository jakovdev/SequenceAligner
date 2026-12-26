#include "bio/kernels.cuh"
#include "util/macros.h"

#define d_static __forceinline__ __device__

__constant__ struct constants C;

enum class method { nw, ga, sw };
using enum method;

struct __align__(16) quad {
	shz v[TILE_ROWS];
};

struct __align__(8) cell {
	shz h, x;
};

struct pair {
	const int *prof;
	const shz *direct; /* direct */
	const u8 *s1, *s2;
	uhz l1, l2;
	void *edges;
	usz tid, stride;
};

struct letters {
	const unsigned *src;
	unsigned shift, lo;

	d_static letters(const u8 *s)
	{
		uintptr_t addr = reinterpret_cast<uintptr_t>(s);
		src = reinterpret_cast<const unsigned *>(addr &
							 ~uintptr_t{ 3 });
		shift = static_cast<unsigned>(addr & 3) * 8;
		lo = *src++;
	}

	d_static unsigned next()
	{
		unsigned hi = *src++;
		unsigned let = __funnelshift_r(lo, hi, shift);
		lo = hi;
		return let;
	}
};

template <method M> d_static shz d_bias()
{
	if constexpr (M == nw)
		return C.pen;
	if constexpr (M == ga)
		return C.ext;
	if constexpr (M == sw)
		return 0;
}

template <method M, kernel_type T> d_static shz d_edge(uhz n)
{
	shz h = 0;
	if constexpr (M == nw)
		h = static_cast<shz>(n) * C.pen;
	if constexpr (M == ga)
		h = n ? static_cast<shz>(n - 1) * max(C.opn, C.ext) +
				    max(C.opn, SCORE_MIN + C.ext) :
			0;
	if constexpr (T == KERNEL_PROFILE)
		h -= static_cast<shz>(n) * d_bias<M>();
	return h;
}

template <uhz B> d_static shz d_byte(int word)
{
	constexpr unsigned sel = B | ((8 | B) * 0x1110u);
	shz v;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(v) : "r"(word), "n"(sel));
	return v;
}

template <method M, uhz B, uhz N>
d_static void d_column(const int (&word)[N], shz opn, shz ext, quad &left,
		       quad &left_x, shz &h, shz &e, shz &diag, shz &score)
{
	shz up = h;
	shz eu = e;
	shz d = diag;
	diag = up;

#pragma unroll
	for (uhz t = 0; t < N; ++t) {
		shz v = d + d_byte<B>(word[t]) - 2 * d_bias<M>();
		shz hl = left.v[t];
		d = hl;
		if constexpr (M == nw)
			v = max(v, max(up, hl));
		if constexpr (M == ga || M == sw) {
			left_x.v[t] = max(hl + opn, left_x.v[t] + ext);
			eu = max(up + opn, eu + ext);
			v = max(v, max(left_x.v[t], eu));
		}
		if constexpr (M == sw) {
			v = max(v, 0);
			score = max(score, v);
		}
		left.v[t] = v;
		up = v;
	}

	h = up;
	e = eu;
}

template <method M, bool FIRST, bool LAST, uhz N, uhz W>
d_static void d_rows(const pair &p, uintptr_t prof, uhz row, unsigned let,
		     shz (&h)[W], shz (&e)[W], shz &diag, shz &score)
{
	constexpr uhz QUADS = M == nw ? 1 : 2;
	quad *cell = static_cast<quad *>(p.edges) + p.tid +
		     static_cast<usz>(row / TILE_ROWS) * QUADS * p.stride;
	uhz at = row % TILE_ROWS;
	shz opn = M == ga ? C.opn - C.ext : C.opn;
	shz ext = M == sw ? C.ext : 0;

	quad left, lx;
	if constexpr (FIRST) {
#pragma unroll
		for (uhz t = 0; t < N; ++t) {
			left.v[t] = d_edge<M, KERNEL_PROFILE>(row + t + 1);
			lx.v[t] = SCORE_MIN;
		}
	} else if constexpr (N == TILE_ROWS) {
		left = cell[0];
		if constexpr (M == ga || M == sw)
			lx = cell[p.stride];
	} else {
		left.v[0] = cell[0].v[at];
		if constexpr (M == ga || M == sw)
			lx.v[0] = cell[p.stride].v[at];
	}

	unsigned code[N];
#pragma unroll
	for (uhz t = 0; t < N; ++t)
		code[t] = ((let >> (8 * t)) & (PROF_CODES - 1)) * sizeof(*code);

	shz dg = diag;
	diag = left.v[N - 1];

#pragma unroll
	for (uhz g = 0; g < W / TILE_ROWS; ++g) {
		int word[N];
#pragma unroll
		for (uhz t = 0; t < N; ++t)
			word[t] = __ldg(reinterpret_cast<const int *>(
				(prof + g * PROF_CODES * sizeof(*word)) |
				code[t]));

		uhz k = g * TILE_ROWS;
		d_column<M, 0>(word, opn, ext, left, lx, h[k], e[k], dg, score);
		++k;
		d_column<M, 1>(word, opn, ext, left, lx, h[k], e[k], dg, score);
		++k;
		d_column<M, 2>(word, opn, ext, left, lx, h[k], e[k], dg, score);
		++k;
		d_column<M, 3>(word, opn, ext, left, lx, h[k], e[k], dg, score);
	}

	if constexpr (LAST)
		return;
	else if constexpr (N == TILE_ROWS) {
		cell[0] = left;
		if constexpr (M == ga || M == sw)
			cell[p.stride] = lx;
	} else {
		cell[0].v[at] = left.v[0];
		if constexpr (M == ga || M == sw)
			cell[p.stride].v[at] = lx.v[0];
	}
}

template <method M, kernel_type T, uhz W, bool FIRST, bool LAST>
	requires(T == KERNEL_PROFILE)
d_static void d_stripe(const pair &p, uhz c0, shz &score)
{
	shz h[W], e[W];
#pragma unroll
	for (uhz k = 0; k < W; ++k) {
		h[k] = d_edge<M, T>(c0 + k + 1);
		e[k] = SCORE_MIN;
	}
	shz diag = d_edge<M, T>(c0);

	uintptr_t prof = reinterpret_cast<uintptr_t>(
		p.prof + static_cast<usz>(c0 / TILE_ROWS) * PROF_CODES);
	letters s1(p.s1);

	uhz row = 0;
	for (; row + TILE_ROWS <= p.l1; row += TILE_ROWS)
		d_rows<M, FIRST, LAST, TILE_ROWS>(p, prof, row, s1.next(), h, e,
						  diag, score);
	if (row < p.l1) {
		unsigned let = s1.next();
		for (; row < p.l1; ++row, let >>= 8)
			d_rows<M, FIRST, LAST, 1>(p, prof, row, let, h, e, diag,
						  score);
	}

	if constexpr (LAST && (M == nw || M == ga)) {
#pragma unroll
		for (uhz k = 0; k < W; ++k) {
			if (k + 1 == p.l2 - c0)
				score = h[k];
		}
	}
}

template <method M, kernel_type T, uhz W, bool FIRST, bool LAST>
	requires(T == KERNEL_DIRECT)
d_static void d_stripe(const pair &p, uhz c0, shz &score)
{
	uhz c2[W];
	shz h[W], e[W];
#pragma unroll
	for (uhz k = 0; k < W; ++k) {
		uhz code = M == sw ? SUB_DIM : 0;
		if (!LAST || k < p.l2 - c0)
			code = p.s2[c0 + k];
		c2[k] = code * SUB_DIM;
		h[k] = d_edge<M, T>(c0 + k + 1);
		e[k] = SCORE_MIN;
	}

	cell *edge = static_cast<cell *>(p.edges) + p.tid;
	shz diag = d_edge<M, T>(c0);
	for (uhz row = 0; row < p.l1; ++row) {
		cell left;
		if constexpr (FIRST)
			left = { d_edge<M, T>(row + 1), SCORE_MIN };
		else
			left = edge[row * p.stride];

		const shz *col = p.direct + p.s1[row];
		shz d = diag;
		shz hl = left.h;
		shz x = left.x;
		diag = left.h;

#pragma unroll
		for (uhz k = 0; k < W; ++k) {
			shz up = h[k];
			shz v = d + col[c2[k]];
			if constexpr (M == nw)
				v = max(v, max(up, hl) + C.pen);
			if constexpr (M == ga || M == sw) {
				x = max(hl + C.opn, x + C.ext);
				e[k] = max(up + C.opn, e[k] + C.ext);
				v = max(v, max(x, e[k]));
			}
			if constexpr (M == sw) {
				v = max(v, 0);
				score = max(score, v);
			}
			d = up;
			h[k] = v;
			hl = v;
		}

		if constexpr (!LAST)
			edge[row * p.stride] = { hl, x };
	}

	if constexpr (LAST && (M == nw || M == ga)) {
#pragma unroll
		for (uhz k = 0; k < W; ++k) {
			if (k + 1 == p.l2 - c0)
				score = h[k];
		}
	}
}

template <method M, kernel_type T, uhz W, bool FIRST>
d_static void d_tail(const pair &p, uhz c0, shz &score)
{
	if constexpr (W > 4) {
		if (p.l2 - c0 <= W - 4) {
			d_tail<M, T, W - 4, FIRST>(p, c0, score);
			return;
		}
	}
	d_stripe<M, T, W, FIRST, true>(p, c0, score);
}

template <method M, kernel_type T, uhz W> d_static shz d_pairwise(const pair &p)
{
	shz score = 0;
	if (p.l2 <= W) {
		d_tail<M, T, W, true>(p, 0, score);
	} else {
		d_stripe<M, T, W, true, false>(p, 0, score);
		uhz c0 = W;
		for (; p.l2 - c0 > W; c0 += W)
			d_stripe<M, T, W, false, false>(p, c0, score);
		d_tail<M, T, W, false>(p, c0, score);
	}

	if constexpr (T == KERNEL_PROFILE && (M == nw || M == ga))
		score += d_bias<M>() * static_cast<shz>(p.l1 + p.l2);
	return score;
}

template <method M, kernel_type T, uhz W>
d_static void d_align(const kernel_args &a)
{
	const shz *direct = nullptr;
	if constexpr (T == KERNEL_DIRECT) {
		constexpr uhz SIZE = (SUB_DIM + 1) * SUB_DIM;
		__shared__ shz s[SIZE];
		for (uhz t = threadIdx.x; t < SIZE; t += blockDim.x) {
			uhz c = t / SUB_DIM;
			uhz a = t % SUB_DIM;
			s[t] = c < SUB_DIM ? C.sub[a * SUB_DIM + c] : SCORE_MIN;
		}
		__syncthreads();
		direct = s;
	}

	usz tid = static_cast<usz>(blockIdx.x) * blockDim.x + threadIdx.x;
	usz threads = static_cast<usz>(gridDim.x) * blockDim.x;
	usz b = profile_row(C.meta[a.first], a.first);
	for (usz n = tid; n < a.count; n += threads) {
		usz o = a.start + n;
		uhz j = static_cast<uhz>(
			(1.f + sqrtf(1.f + 8.f * static_cast<float>(o))) * .5f);
		while (alignments(static_cast<usz>(j)) > o)
			--j;
		while (alignments(static_cast<usz>(j) + 1) <= o)
			++j;
		usz l = alignments(static_cast<usz>(j));
		uhz k = static_cast<uhz>(o - l);
		uhz i = k < (j & ~(WINDOW_MAX - 1)) ? C.order[k] : k;

		struct meta m1 = C.meta[i];
		struct meta m2 = C.meta[j];
		a.scores[l + i - a.start] = d_pairwise<M, T, W>(pair{
			.prof = a.prof + (profile_row(m2, j) - b) * PROF_CODES,
			.direct = direct,
			.s1 = C.codes + m1.off,
			.s2 = C.codes + m2.off,
			.l1 = m1.len,
			.l2 = m2.len,
			.edges = a.edges,
			.tid = tid,
			.stride = threads,
		});
	}
}

#define KERNEL(M, T, W)                                    \
	__global__ void kernel_##M##_##T##W(kernel_args a) \
	{                                                  \
		d_align<M, KERNEL_##T, W>(a);              \
	}
#define KERNEL_METHODS(T, W) \
	KERNEL(nw, T, W)     \
	KERNEL(ga, T, W)     \
	KERNEL(sw, T, W)

extern "C" {
KERNEL_VARIANTS(KERNEL_METHODS)

__global__ void kernel_profile(kernel_args args)
{
	usz tid = static_cast<usz>(blockIdx.x) * blockDim.x + threadIdx.x;
	usz threads = static_cast<usz>(gridDim.x) * blockDim.x;
	usz words = static_cast<usz>(args.cols) * PROF_CODES;
	usz base = profile_row(C.meta[args.first], args.first);
	for (usz n = tid; n < words; n += threads) {
		uhz j = args.first + static_cast<uhz>(n / PROF_CODES);
		uhz c = static_cast<uhz>(n % PROF_CODES);
		struct meta m = C.meta[j];
		const u8 *s = C.codes + m.off;
		int *dst =
			args.prof + (profile_row(m, j) - base) * PROF_CODES + c;

		unsigned word = 0;
		for (uhz row = 0; row < m.len; ++row) {
			shz v = c < SUB_DIM ? C.sub[c * SUB_DIM + s[row]] : 0;
			word |= static_cast<unsigned>(v & 0xFF)
				<< (8 * (row % TILE_ROWS));
			if (row % TILE_ROWS != TILE_ROWS - 1 && row + 1 < m.len)
				continue;
			*dst = static_cast<int>(word);
			dst += PROF_CODES;
			word = 0;
		}
	}
}
}
