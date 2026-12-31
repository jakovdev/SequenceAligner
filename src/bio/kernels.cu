#include "bio/kernels.cuh"
#include "util/macros.h"

#define d_static __forceinline__ __device__

__constant__ struct constants C;

enum class method { nw, ga, sw };
using enum method;

template <method M> constexpr bool d_affine = M == ga || M == sw;
template <method M> constexpr bool d_global = M == nw || M == ga;

struct __align__(16) quad {
	s32 v[TILE_ROWS];
};

struct __align__(8) cell {
	s32 h, x;
};

struct pair {
	const int *prof;
	const s32 *direct;
	const u8 *s1, *s2;
	u32 l1, l2;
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

template <method M> d_static s32 d_bias()
{
	return d_global<M> ? C.ext : 0;
}

template <method M> d_static s32 d_edge(u32 n)
{
	if constexpr (M == ga) {
		if (!n)
			return 0;
		s32 step = max(C.opn, C.ext) - C.ext;
		s32 first = max(C.opn, SCORE_MIN + C.ext) - C.ext;
		return static_cast<s32>(n - 1) * step + first;
	}
	return 0;
}

template <method M> d_static s32 d_open()
{
	return C.opn - (M == ga ? C.ext : 0);
}

template <method M> d_static s32 d_gap(s32 h)
{
	return M == sw ? h + d_open<M>() : SCORE_MIN;
}

template <method M>
d_static s32 d_cell(s32 v, s32 up, s32 left, s32 &e, s32 &x, s32 &score)
{
	if constexpr (M == nw)
		v = max(v, max(up, left));
	if constexpr (M == ga) {
		x = max(left + d_open<M>(), x);
		e = max(up + d_open<M>(), e);
		v = max(v, max(x, e));
	}
	if constexpr (M == sw) {
		v = max(v, max(x, e));
		v = max(v, 0);
		score = max(score, v);
		s32 open = v + d_open<M>();
		x = max(x + C.ext, open);
		e = max(e + C.ext, open);
	}
	return v;
}

template <u32 B> d_static s32 d_byte(int word)
{
	constexpr unsigned sel = B | ((8 | B) * 0x1110u);
	s32 v;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(v) : "r"(word), "n"(sel));
	return v;
}

template <method M, u32 W>
d_static void d_final(const s32 (&h)[W], u32 cols, s32 &score)
{
	if constexpr (d_global<M>) {
#pragma unroll
		for (u32 k = 0; k < W; ++k) {
			if (k + 1 == cols)
				score = h[k];
		}
	}
}

template <method M, u32 B, u32 N>
d_static void d_column(const int (&word)[N], quad &left, quad &left_x, s32 &h,
		       s32 &e, s32 &diag, s32 &score)
{
	s32 up = h;
	s32 eu = e;
	s32 d = diag;
	diag = up;

#pragma unroll
	for (u32 t = 0; t < N; ++t) {
		s32 v = d + d_byte<B>(word[t]) - 2 * d_bias<M>();
		s32 hl = left.v[t];
		v = d_cell<M>(v, up, hl, eu, left_x.v[t], score);
		d = hl;
		left.v[t] = v;
		up = v;
	}

	h = up;
	e = eu;
}

template <method M, bool FIRST, bool LAST, u32 N, u32 W>
d_static void d_rows(const pair &p, uintptr_t prof, u32 row, unsigned let,
		     s32 (&h)[W], s32 (&e)[W], s32 &diag, s32 &score)
{
	constexpr u32 QUADS = d_affine<M> ? 2 : 1;
	quad *cell = static_cast<quad *>(p.edges) + p.tid +
		     static_cast<usz>(row / TILE_ROWS) * QUADS * p.stride;
	u32 at = row % TILE_ROWS;

	quad left, lx;
	if constexpr (FIRST) {
#pragma unroll
		for (u32 t = 0; t < N; ++t) {
			left.v[t] = d_edge<M>(row + t + 1);
			lx.v[t] = d_gap<M>(left.v[t]);
		}
	} else if constexpr (N == TILE_ROWS) {
		left = cell[0];
		if constexpr (d_affine<M>)
			lx = cell[p.stride];
	} else {
		left.v[0] = cell[0].v[at];
		if constexpr (d_affine<M>)
			lx.v[0] = cell[p.stride].v[at];
	}

	unsigned code[N];
#pragma unroll
	for (u32 t = 0; t < N; ++t)
		code[t] = ((let >> (8 * t)) & (PROF_CODES - 1)) * sizeof(*code);

	s32 dg = diag;
	diag = left.v[N - 1];

#pragma unroll
	for (u32 g = 0; g < W / TILE_ROWS; ++g) {
		int word[N];
#pragma unroll
		for (u32 t = 0; t < N; ++t)
			word[t] = __ldg(reinterpret_cast<const int *>(
				(prof + g * PROF_CODES * sizeof(*word)) |
				code[t]));

		u32 k = g * TILE_ROWS;
		d_column<M, 0>(word, left, lx, h[k], e[k], dg, score);
		++k;
		d_column<M, 1>(word, left, lx, h[k], e[k], dg, score);
		++k;
		d_column<M, 2>(word, left, lx, h[k], e[k], dg, score);
		++k;
		d_column<M, 3>(word, left, lx, h[k], e[k], dg, score);
	}

	if constexpr (LAST)
		return;
	else if constexpr (N == TILE_ROWS) {
		cell[0] = left;
		if constexpr (d_affine<M>)
			cell[p.stride] = lx;
	} else {
		cell[0].v[at] = left.v[0];
		if constexpr (d_affine<M>)
			cell[p.stride].v[at] = lx.v[0];
	}
}

template <method M, kernel_type T, u32 W, bool FIRST, bool LAST>
	requires(T == KERNEL_PROFILE)
d_static void d_stripe(const pair &p, u32 c0, s32 &score)
{
	s32 h[W], e[W];
#pragma unroll
	for (u32 k = 0; k < W; ++k) {
		h[k] = d_edge<M>(c0 + k + 1);
		e[k] = d_gap<M>(h[k]);
	}
	s32 diag = d_edge<M>(c0);

	uintptr_t prof = reinterpret_cast<uintptr_t>(
		p.prof + static_cast<usz>(c0 / TILE_ROWS) * PROF_CODES);
	letters s1(p.s1);

	u32 row = 0;
	for (; row + TILE_ROWS <= p.l1; row += TILE_ROWS)
		d_rows<M, FIRST, LAST, TILE_ROWS>(p, prof, row, s1.next(), h, e,
						  diag, score);
	if (row < p.l1) {
		unsigned let = s1.next();
		for (; row < p.l1; ++row, let >>= 8)
			d_rows<M, FIRST, LAST, 1>(p, prof, row, let, h, e, diag,
						  score);
	}

	if constexpr (LAST)
		d_final<M>(h, p.l2 - c0, score);
}

template <method M, kernel_type T, u32 W, bool FIRST, bool LAST>
	requires(T == KERNEL_DIRECT)
d_static void d_stripe(const pair &p, u32 c0, s32 &score)
{
	u32 c2[W];
	s32 h[W], e[W];
#pragma unroll
	for (u32 k = 0; k < W; ++k) {
		u32 code = M == sw ? SUB_DIM : 0;
		if (!LAST || k < p.l2 - c0)
			code = p.s2[c0 + k];
		c2[k] = code * SUB_DIM;
		h[k] = d_edge<M>(c0 + k + 1);
		e[k] = d_gap<M>(h[k]);
	}

	cell *edge = static_cast<cell *>(p.edges) + p.tid;
	s32 diag = d_edge<M>(c0);
	for (u32 row = 0; row < p.l1; ++row) {
		s32 hl, x = 0;
		if constexpr (FIRST) {
			hl = d_edge<M>(row + 1);
			x = d_gap<M>(hl);
		} else {
			hl = edge[row * p.stride].h;
			if constexpr (d_affine<M>)
				x = edge[row * p.stride].x;
		}

		const s32 *col = p.direct + p.s1[row];
		s32 d = diag;
		diag = hl;

#pragma unroll
		for (u32 k = 0; k < W; ++k) {
			s32 up = h[k];
			s32 v = d_cell<M>(d + col[c2[k]], up, hl, e[k], x,
					  score);
			d = up;
			h[k] = v;
			hl = v;
		}

		if constexpr (!LAST) {
			edge[row * p.stride].h = hl;
			if constexpr (d_affine<M>)
				edge[row * p.stride].x = x;
		}
	}

	if constexpr (LAST)
		d_final<M>(h, p.l2 - c0, score);
}

template <method M, kernel_type T, u32 W, bool FIRST>
d_static void d_tail(const pair &p, u32 c0, s32 &score)
{
	if constexpr (W > 4) {
		if (p.l2 - c0 <= W - 4) {
			d_tail<M, T, W - 4, FIRST>(p, c0, score);
			return;
		}
	}
	d_stripe<M, T, W, FIRST, true>(p, c0, score);
}

template <method M, kernel_type T, u32 W> d_static s32 d_pairwise(const pair &p)
{
	s32 score = 0;
	if (p.l2 <= W) {
		d_tail<M, T, W, true>(p, 0, score);
	} else {
		d_stripe<M, T, W, true, false>(p, 0, score);
		u32 c0 = W;
		for (; p.l2 - c0 > W; c0 += W)
			d_stripe<M, T, W, false, false>(p, c0, score);
		d_tail<M, T, W, false>(p, c0, score);
	}

	if constexpr (d_global<M>)
		score += d_bias<M>() * static_cast<s32>(p.l1 + p.l2);
	return score;
}

d_static unsigned d_equal(unsigned a, unsigned b)
{
	unsigned x = a ^ b;
	return ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu);
}

d_static bool d_similar(const u8 *seqs, const meta *meta, float thresh, u32 i,
			u32 j)
{
	struct meta m1 = meta[i];
	struct meta m2 = meta[j];
	u32 ml = min(m1.len, m2.len);

	letters s1(seqs + m1.off);
	letters s2(seqs + m2.off);
	u32 matches = 0;
	u32 k = 0;
	for (; k + TILE_ROWS <= ml; k += TILE_ROWS)
		matches += __popc(d_equal(s1.next(), s2.next()));
	if (k < ml) {
		unsigned mask = (1u << (8 * (ml - k))) - 1;
		matches += __popc(d_equal(s1.next(), s2.next()) & mask);
	}
	return static_cast<float>(matches) / static_cast<float>(ml) >= thresh;
}

template <method M, kernel_type T, u32 W>
d_static void d_align(const kernel_args &a)
{
	const s32 *direct = nullptr;
	if constexpr (T == KERNEL_DIRECT) {
		constexpr u32 SIZE = (SUB_DIM + 1) * SUB_DIM;
		__shared__ s32 s[SIZE];
		for (u32 t = threadIdx.x; t < SIZE; t += blockDim.x) {
			u32 c = t / SUB_DIM;
			u32 a = t % SUB_DIM;
			s[t] = c < SUB_DIM ? C.sub[a * SUB_DIM + c] -
						     2 * d_bias<M>() :
					     SCORE_MIN;
		}
		__syncthreads();
		direct = s;
	}

	usz tid = static_cast<usz>(blockIdx.x) * blockDim.x + threadIdx.x;
	usz threads = static_cast<usz>(gridDim.x) * blockDim.x;
	usz b = profile_row(C.meta[a.first], a.first);
	for (usz n = tid; n < a.count; n += threads) {
		usz o = a.start + n;
		u32 j = static_cast<u32>(
			(1.f + sqrtf(1.f + 8.f * static_cast<float>(o))) * .5f);
		while (pair_count(j) > o)
			--j;
		while (pair_count(j + 1) <= o)
			++j;
		u64 l = pair_count(j);
		u32 k = static_cast<u32>(o - l);
		u32 i = k < (j & ~(WINDOW_MAX - 1)) ? C.order[k] : k;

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

__global__ void kernel_filter_scan(const u8 *seqs, const struct meta *meta,
				   float thresh, const u32 *rows,
				   const u32 *cols, u8 *hit, u32 row_n,
				   usz count)
{
	usz tid = static_cast<usz>(blockIdx.x) * blockDim.x + threadIdx.x;
	usz threads = static_cast<usz>(gridDim.x) * blockDim.x;
	for (usz n = tid; n < count; n += threads) {
		u32 row = static_cast<u32>(n % row_n);
		if (*static_cast<volatile u8 *>(hit + row))
			continue;
		if (d_similar(seqs, meta, thresh, rows[row], cols[n / row_n]))
			hit[row] = 1;
	}
}

__global__ void kernel_filter_block(const u8 *seqs, const struct meta *meta,
				    float thresh, const u32 *ids, u32 *bits,
				    u32 stride, usz start, usz count)
{
	usz tid = static_cast<usz>(blockIdx.x) * blockDim.x + threadIdx.x;
	usz threads = static_cast<usz>(gridDim.x) * blockDim.x;
	for (usz n = tid; n < count; n += threads) {
		usz o = start + n;
		u32 s = static_cast<u32>(
			(1.f + sqrtf(1.f + 8.f * static_cast<float>(o))) * .5f);
		while (pair_count(s) > o)
			--s;
		while (pair_count(s + 1) <= o)
			++s;
		u32 t = static_cast<u32>(o - pair_count(s));
		if (d_similar(seqs, meta, thresh, ids[s], ids[t]))
			atomicOr(bits + static_cast<usz>(s) * stride + t / 32,
				 1u << (t % 32));
	}
}

__global__ void kernel_profile(kernel_args args)
{
	usz tid = static_cast<usz>(blockIdx.x) * blockDim.x + threadIdx.x;
	usz threads = static_cast<usz>(gridDim.x) * blockDim.x;
	usz words = static_cast<usz>(args.cols) * SUB_DIM;
	usz base = profile_row(C.meta[args.first], args.first);
	for (usz n = tid; n < words; n += threads) {
		u32 j = args.first + static_cast<u32>(n / SUB_DIM);
		u32 c = static_cast<u32>(n % SUB_DIM);
		struct meta m = C.meta[j];
		const u8 *s = C.codes + m.off;
		int *dst =
			args.prof + (profile_row(m, j) - base) * PROF_CODES + c;

		unsigned word = 0;
		for (u32 row = 0; row < m.len; ++row) {
			s32 v = C.sub[c * SUB_DIM + s[row]];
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
