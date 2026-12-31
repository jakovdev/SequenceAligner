#ifndef SYSTEM_SIMD_H
#define SYSTEM_SIMD_H

#if defined(__SSE2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <string.h>

#include "system/types.h"

#define INLINE [[gnu::always_inline]] static inline

#if defined(__AVX512BW__)
#define VBYTES 64
#elif defined(__AVX2__)
#define VBYTES 32
#else
#define VBYTES 16
#endif

#define LANES_32 (VBYTES / sizeof(s32))
#define LANES_16 (VBYTES / sizeof(s16))
#define LANES_08 (VBYTES / sizeof(u8))

typedef s32 v32 [[gnu::vector_size(VBYTES)]];
typedef s16 v16 [[gnu::vector_size(VBYTES)]];
typedef u8 v8 [[gnu::vector_size(VBYTES)]];
typedef u16 vecu [[gnu::vector_size(VBYTES)]];

enum width { W32, W16, W08 };

typedef union {
	v32 r32;
	v16 r16;
	v8 r8;
} vec;

INLINE u32 vlanes(enum width W)
{
	return W == W32 ? LANES_32 : W == W16 ? LANES_16 : LANES_08;
}

INLINE vec vsplat(enum width W, s32 x)
{
	if (W == W32)
		return (vec){ .r32 = (v32){} + x };
	if (W == W16)
		return (vec){ .r16 = (v16){} + (s16)x };
	return (vec){ .r8 = (v8){} + (u8)x };
}

INLINE s32 vlane(enum width W, vec v, u32 l)
{
	return W == W32 ? v.r32[l] : W == W16 ? v.r16[l] : v.r8[l];
}

INLINE void vlane_set(enum width W, vec *v, u32 l, s32 x)
{
	if (W == W32)
		v->r32[l] = x;
	else if (W == W16)
		v->r16[l] = (s16)x;
	else
		v->r8[l] = (u8)x;
}

INLINE vec vadd(enum width W, vec a, vec b)
{
	if (W == W32)
		return (vec){ .r32 = a.r32 + b.r32 };
	if (W == W16)
		return (vec){ .r16 = a.r16 + b.r16 };
	return (vec){ .r8 = a.r8 + b.r8 };
}

INLINE vec vsub(enum width W, vec a, vec b)
{
	if (W == W32)
		return (vec){ .r32 = a.r32 - b.r32 };
	if (W == W16)
		return (vec){ .r16 = a.r16 - b.r16 };
	return (vec){ .r8 = a.r8 - b.r8 };
}

INLINE v8 simd_vmax08(v8 a, v8 b)
{
#if defined(__AVX512BW__)
	return (v8)_mm512_max_epu8((__m512i)a, (__m512i)b);
#elif defined(__AVX2__)
	return (v8)_mm256_max_epu8((__m256i)a, (__m256i)b);
#elif defined(__SSE2__)
	return (v8)_mm_max_epu8((__m128i)a, (__m128i)b);
#elif defined(__aarch64__) && defined(__ARM_NEON)
	return (v8)vmaxq_u8((uint8x16_t)a, (uint8x16_t)b);
#else
	v8 m = (v8)(a > b);
	return (a & m) | (b & ~m);
#endif
}

INLINE v16 simd_vmax16(v16 a, v16 b)
{
#if defined(__AVX512BW__)
	return (v16)_mm512_max_epi16((__m512i)a, (__m512i)b);
#elif defined(__AVX2__)
	return (v16)_mm256_max_epi16((__m256i)a, (__m256i)b);
#elif defined(__SSE2__)
	return (v16)_mm_max_epi16((__m128i)a, (__m128i)b);
#elif defined(__aarch64__) && defined(__ARM_NEON)
	return (v16)vmaxq_s16((int16x8_t)a, (int16x8_t)b);
#else
	v16 m = a > b;
	return (a & m) | (b & ~m);
#endif
}

INLINE v32 simd_vmax32(v32 a, v32 b)
{
#if defined(__AVX512BW__)
	return (v32)_mm512_max_epi32((__m512i)a, (__m512i)b);
#elif defined(__AVX2__)
	return (v32)_mm256_max_epi32((__m256i)a, (__m256i)b);
#elif defined(__SSE4_1__)
	return (v32)_mm_max_epi32((__m128i)a, (__m128i)b);
#elif defined(__aarch64__) && defined(__ARM_NEON)
	return (v32)vmaxq_s32((int32x4_t)a, (int32x4_t)b);
#else
	v32 m = a > b;
	return (a & m) | (b & ~m);
#endif
}

INLINE vec vmax(enum width W, vec a, vec b)
{
	if (W == W32)
		return (vec){ .r32 = simd_vmax32(a.r32, b.r32) };
	if (W == W16)
		return (vec){ .r16 = simd_vmax16(a.r16, b.r16) };
	return (vec){ .r8 = simd_vmax08(a.r8, b.r8) };
}

INLINE vec vadds08(vec a, vec b)
{
#if defined(__AVX512BW__)
	return (vec){ .r8 = (v8)_mm512_adds_epu8((__m512i)a.r8,
						 (__m512i)b.r8) };
#elif defined(__AVX2__)
	return (vec){ .r8 = (v8)_mm256_adds_epu8((__m256i)a.r8,
						 (__m256i)b.r8) };
#elif defined(__SSE2__)
	return (vec){ .r8 = (v8)_mm_adds_epu8((__m128i)a.r8, (__m128i)b.r8) };
#elif defined(__aarch64__) && defined(__ARM_NEON)
	return (vec){ .r8 = (v8)vqaddq_u8((uint8x16_t)a.r8, (uint8x16_t)b.r8) };
#else
	v8 sum = a.r8 + b.r8;
	return (vec){ .r8 = sum | (v8)(sum < a.r8) };
#endif
}

INLINE vec vsubs08(vec a, vec b)
{
#if defined(__AVX512BW__)
	return (vec){ .r8 = (v8)_mm512_subs_epu8((__m512i)a.r8,
						 (__m512i)b.r8) };
#elif defined(__AVX2__)
	return (vec){ .r8 = (v8)_mm256_subs_epu8((__m256i)a.r8,
						 (__m256i)b.r8) };
#elif defined(__SSE2__)
	return (vec){ .r8 = (v8)_mm_subs_epu8((__m128i)a.r8, (__m128i)b.r8) };
#elif defined(__aarch64__) && defined(__ARM_NEON)
	return (vec){ .r8 = (v8)vqsubq_u8((uint8x16_t)a.r8, (uint8x16_t)b.r8) };
#else
	return (vec){ .r8 = simd_vmax08(a.r8, b.r8) - b.r8 };
#endif
}

INLINE vec vor_if_eq(enum width W, vec acc, vec v, vec a, vec b)
{
	if (W == W32)
		return (vec){ .r32 = acc.r32 | (v.r32 & (a.r32 == b.r32)) };
	return (vec){ .r16 = acc.r16 | (v.r16 & (a.r16 == b.r16)) };
}

INLINE vec vzero_if08(vec v, vec code, u8 x)
{
	return (vec){ .r8 = v.r8 & (v8)(code.r8 != x) };
}

INLINE void vsum08(vecu *even, vecu *odd, vec v)
{
	*even += (vecu)v.r8 & 0xff;
	*odd += (vecu)v.r8 >> 8;
}

INLINE vec vload_codes(enum width W, const u8 *src)
{
	if (W == W32) {
		[[gnu::vector_size(LANES_32)]] u8 bytes;
		memcpy(&bytes, src, sizeof(bytes));
		return (vec){ .r32 = __builtin_convertvector(bytes, v32) };
	}
	if (W == W16) {
		[[gnu::vector_size(LANES_16)]] u8 bytes;
		memcpy(&bytes, src, sizeof(bytes));
		return (vec){ .r16 = __builtin_convertvector(bytes, v16) };
	}
	vec v;
	memcpy(&v.r8, src, sizeof(v.r8));
	return v;
}

INLINE vec simd_lookup08(const u8 *row, vec code)
{
#if defined(__AVX512BW__)
	__m512i c = (__m512i)code.r8;
	const __m128i *t = (const __m128i *)row;
	__m512i lo = _mm512_broadcast_i32x4(_mm_load_si128(t));
	__m512i hi = _mm512_broadcast_i32x4(_mm_load_si128(t + 1));
	__mmask64 m = _mm512_test_epi8_mask(c, _mm512_set1_epi8(16));
	return (vec){ .r8 = (v8)_mm512_mask_shuffle_epi8(
			      _mm512_shuffle_epi8(lo, c), m, hi, c) };
#elif defined(__AVX2__)
	__m256i c = (__m256i)code.r8;
	const __m128i *t = (const __m128i *)row;
	__m256i lo = _mm256_broadcastsi128_si256(_mm_load_si128(t));
	__m256i hi = _mm256_broadcastsi128_si256(_mm_load_si128(t + 1));
	return (vec){ .r8 = (v8)_mm256_blendv_epi8(_mm256_shuffle_epi8(lo, c),
						   _mm256_shuffle_epi8(hi, c),
						   _mm256_slli_epi16(c, 3)) };
#elif defined(__SSE4_1__)
	__m128i c = (__m128i)code.r8;
	const __m128i *t = (const __m128i *)row;
	__m128i lo = _mm_load_si128(t);
	__m128i hi = _mm_load_si128(t + 1);
	return (vec){ .r8 = (v8)_mm_blendv_epi8(_mm_shuffle_epi8(lo, c),
						_mm_shuffle_epi8(hi, c),
						_mm_slli_epi16(c, 3)) };
#elif defined(__aarch64__) && defined(__ARM_NEON)
	uint8x16x2_t t = { { vld1q_u8(row), vld1q_u8(row + 16) } };
	return (vec){ .r8 = (v8)vqtbl2q_u8(t, (uint8x16_t)code.r8) };
#else
	vec v;
	for (u32 l = 0; l < LANES_08; l++)
		v.r8[l] = row[code.r8[l]];
	return v;
#endif
}

INLINE vec simd_lookup16(const s16 *row, vec code)
{
#if defined(__AVX512BW__)
	return (vec){ .r16 = (v16)_mm512_permutexvar_epi16(
			      (__m512i)code.r16, _mm512_load_si512(row)) };
#elif defined(__AVX2__)
	__m256i c = (__m256i)code.r16;
	__m256i sel = _mm256_add_epi16(
		_mm256_mullo_epi16(_mm256_and_si256(c, _mm256_set1_epi16(7)),
				   _mm256_set1_epi16(0x0202)),
		_mm256_set1_epi16(0x0100));
	__m256i b3 = _mm256_srai_epi16(_mm256_slli_epi16(c, 12), 15);
	__m256i b4 = _mm256_srai_epi16(_mm256_slli_epi16(c, 11), 15);
#define PART(i)                                                         \
	_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128( \
				    (const __m128i *)row + (i))),       \
			    sel)
	__m256i lo = _mm256_blendv_epi8(PART(0), PART(1), b3);
	__m256i hi = _mm256_blendv_epi8(PART(2), PART(3), b3);
#undef PART
	return (vec){ .r16 = (v16)_mm256_blendv_epi8(lo, hi, b4) };
#elif defined(__SSE4_1__)
	__m128i c = (__m128i)code.r16;
	__m128i sel = _mm_add_epi16(
		_mm_mullo_epi16(_mm_and_si128(c, _mm_set1_epi16(7)),
				_mm_set1_epi16(0x0202)),
		_mm_set1_epi16(0x0100));
	__m128i b3 = _mm_srai_epi16(_mm_slli_epi16(c, 12), 15);
	__m128i b4 = _mm_srai_epi16(_mm_slli_epi16(c, 11), 15);
#define PART(i) \
	_mm_shuffle_epi8(_mm_load_si128((const __m128i *)row + (i)), sel)
	__m128i lo = _mm_blendv_epi8(PART(0), PART(1), b3);
	__m128i hi = _mm_blendv_epi8(PART(2), PART(3), b3);
#undef PART
	return (vec){ .r16 = (v16)_mm_blendv_epi8(lo, hi, b4) };
#elif defined(__aarch64__) && defined(__ARM_NEON)
	const u8 *bytes = (const u8 *)row;
	uint8x16x4_t t = { { vld1q_u8(bytes), vld1q_u8(bytes + 16),
			     vld1q_u8(bytes + 32), vld1q_u8(bytes + 48) } };
	uint16x8_t sel =
		vmlaq_n_u16(vdupq_n_u16(0x0100), (uint16x8_t)code.r16, 0x0202);
	return (vec){ .r16 = (v16)vqtbl4q_u8(t, (uint8x16_t)sel) };
#else
	vec v;
	for (u32 l = 0; l < LANES_16; l++)
		v.r16[l] = row[code.r16[l]];
	return v;
#endif
}

INLINE vec simd_lookup32(const s32 *row, vec code)
{
#if defined(__AVX512BW__)
	return (vec){ .r32 = (v32)_mm512_permutex2var_epi32(
			      _mm512_load_si512(row), (__m512i)code.r32,
			      _mm512_load_si512(row + LANES_32)) };
#elif defined(__AVX2__)
	const __m256i *t = (const __m256i *)row;
	__m256i c = (__m256i)code.r32;
	__m256 b3 = _mm256_castsi256_ps(_mm256_slli_epi32(c, 28));
	__m256 b4 = _mm256_castsi256_ps(_mm256_slli_epi32(c, 27));
#define PART(i)              \
	_mm256_castsi256_ps( \
		_mm256_permutevar8x32_epi32(_mm256_load_si256(t + (i)), c))
	__m256 lo = _mm256_blendv_ps(PART(0), PART(1), b3);
	__m256 hi = _mm256_blendv_ps(PART(2), PART(3), b3);
#undef PART
	return (vec){ .r32 = (v32)_mm256_blendv_ps(lo, hi, b4) };
#else
	vec v;
	for (u32 l = 0; l < LANES_32; l++)
		v.r32[l] = row[code.r32[l]];
	return v;
#endif
}

INLINE vec vlookup(enum width W, const void *row, vec code)
{
	if (W == W32)
		return simd_lookup32(row, code);
	if (W == W16)
		return simd_lookup16(row, code);
	return simd_lookup08(row, code);
}

#endif /* SYSTEM_SIMD_H */
