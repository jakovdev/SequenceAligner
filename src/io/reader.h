#ifndef IO_READER_H
#define IO_READER_H

#include "io/input.h"

struct read {
	u8 *file;
	const u8 *fend;
	const char *ext;
};

enum reader_result { READER_SUCCESS, READER_ERROR, READER_UNSUPPORTED };
struct reader {
	enum reader_result (*const read)(struct read, struct input *);
	struct reader *next;
};

#define READER_REGISTER(ID, READER)                            \
	static struct reader reader_##ID = { .read = READER }; \
	[[gnu::constructor]] static void register_##ID(void)   \
	{                                                      \
		reader_register(&reader_##ID);                 \
	}

enum : u8 { CH_BAD, CH_SKIP, CH_CORRUPT, CH_END, CH_QUOTE, CH_LETTER };

void reader_table(u8 table[static UINT8_MAX + 1]);

[[gnu::nonnull]]
bool reader_push(struct input *in, u32 len);

bool sequence_length_limit(u32 len);

void reader_register(struct reader *reader);

#endif /* IO_READER_H */
