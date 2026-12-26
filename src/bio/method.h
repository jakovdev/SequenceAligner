#ifndef BIO_METHOD_H
#define BIO_METHOD_H

#include "system/types.h"
#include "io/input.h"

struct meta {
	uhz off;
	uhz len;
};

constexpr uhz LUT_SIZE = 1 << 7;
extern shz LUT[LUT_SIZE];
constexpr uhz SUB_DIM = 24;
extern shz SUB[SUB_DIM][SUB_DIM];

extern shz GAP_PEN;
extern shz GAP_OPN;
extern shz GAP_EXT;
constexpr shz SCORE_MIN = SHZ_MIN / 2;
constexpr snz SCORE_MIN_N = SNZ_MIN / 2;

constexpr uhz SEQ_N_MIN = 2;
constexpr uhz SEQ_LEN_MIN = 1;
constexpr uhz SEQ_LEN_MAX = UHZ_MAX - 1;

#define LEN_BAD(l) (l < SEQ_LEN_MIN || l > SEQ_LEN_MAX)
#define SEQ_BAD(s) (!*s)

constexpr usz WINDOW_MIN = 64;
constexpr usz WINDOW_MAX = 1024;

struct group {
	usz off;
	uhz cols;
	uhz lmin;
	uhz min;
	uhz count;
	uhz idx[LANES_N];
	uhz len[LANES_N];
};

struct groups {
	struct group *list;
	u8 *letters;
	usz num;
	uhz lanes;
};

typedef void (*align_fn)(struct input, struct groups, uhz lo, uhz n,
			 void *restrict edge, void *restrict prof, shz *scores);

extern const struct methods {
	const align_fn method;
	const align_fn method16;
	struct arg_callback (*const validate)(void);
	const char *kernel;
	const char *name;
	const char *arg;
	const enum { GAP_LINEAR, GAP_AFFINE } gap;
} __start_methods[], __stop_methods[], *ALIGN;

#if HAVE_NARROW
#define ALIGN_NARROW(ARG) .method16 = align_##ARG##16
#else
#define ALIGN_NARROW(ARG)
#endif

#define ALIGN_REGISTER(NAME, ARG, GAP)                                  \
	[[gnu::weak]] struct arg_callback validate_##ARG(void);         \
	static const struct methods __method_##ARG                      \
		__attribute__((SECTION(struct methods, "methods"))) = { \
			.method = align_##ARG,                          \
			ALIGN_NARROW(ARG),                              \
			.validate = validate_##ARG,                     \
			.kernel = "kernel_" #ARG,                       \
			.arg = #ARG,                                    \
			.name = NAME,                                   \
			.gap = GAP,                                     \
		}

#endif /* BIO_METHOD_H */
