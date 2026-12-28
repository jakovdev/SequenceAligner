#ifndef IO_OUTPUT_H
#define IO_OUTPUT_H

#include "system/types.h"

struct input;
struct output {
	s32 *restrict matrix;
	u32 dim;
};

[[gnu::nonnull]]
bool output_load(struct output *, struct input);

bool output_flush(struct output, struct input);
[[gnu::nonnull]]
void output_free(struct output *);

#endif /* IO_OUTPUT_H */
