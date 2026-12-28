#ifndef BIO_METHOD_H
#define BIO_METHOD_H

#include "system/simd.h"
#include "io/input.h"

extern shz LUT[LUT_SIZE];
extern shz SUB[SUB_DIM][SUB_DIM];

extern shz GAP_PEN;
extern shz GAP_OPN;
extern shz GAP_EXT;

struct group {
	usz off;
	uhz len_max;
	uhz len_min;
	uhz idx_min;
	uhz count;
	uhz idx[LANES_08];
	uhz len[LANES_08];
};

struct batch {
	const struct input *in;
	const u8 *letters;
	shz *matrix;
	uhz lo, n;
	uhz n_used;
	u8 used[SUB_DIM];
};

struct kernel {
	void (*init)(void *memory);
	void (*run)(const struct batch *, const struct group *, void *memory);
};

enum gap_model { LINEAR, AFFINE };

struct arg_callback;

struct aligner {
	const char *name;
	const char *arg;
	const char *gpu_kernel;
	enum gap_model gap;
	struct kernel (*kernel)(u32 max_len, usz *lanes);
	usz (*memory_size)(u32 max_len);
	struct arg_callback (*validate)(void);
	struct aligner *next;
};

extern const struct aligner *ALIGNER;

void aligner_register(struct aligner *aligner);
const struct aligner *aligner_find(const char *str);

#define ALIGNER_REGISTER(ID, ...)                             \
	static struct aligner aligner_##ID = { __VA_ARGS__ }; \
	[[gnu::constructor]] static void register_##ID(void)  \
	{                                                     \
		aligner_register(&aligner_##ID);              \
	}

#endif /* BIO_METHOD_H */
