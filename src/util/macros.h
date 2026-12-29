#ifndef UTIL_MACROS_H
#define UTIL_MACROS_H

#define byteof(ptr, nmemb) (sizeof(*(ptr)) * (nmemb))
#define pair_count(n) (((u64)(n) * ((u64)(n) - 1)) >> 1)

#if !defined(NDEBUG) && defined(__CUDA_ARCH__)
#define unreachable_release() __trap()
#elif !defined(NDEBUG) && defined(__x86_64__)
#define unreachable_release() __asm__ volatile("int $0x03")
#elif !defined(NDEBUG) && defined(__aarch64__)
#define unreachable_release() __asm__ volatile("brk #0")
#elif !defined(NDEBUG)
#define unreachable_release() __builtin_trap()
#elif defined(NDEBUG)
#define unreachable_release() __builtin_unreachable()
#endif

#ifndef __cplusplus
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif

#endif /* UTIL_MACROS_H */
