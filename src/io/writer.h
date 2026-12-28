#ifndef IO_WRITER_H
#define IO_WRITER_H

#include "io/input.h"
#include "io/output.h"

enum writer_result { WRITER_SUCCESS, WRITER_ERROR, WRITER_UNSUPPORTED };
struct writer {
	enum writer_result (*const write)(struct output, struct input,
					  const char *);
	struct writer *next;
};

#define WRITER_REGISTER(ID, WRITER)                             \
	static struct writer writer_##ID = { .write = WRITER }; \
	[[gnu::constructor]] static void register_##ID(void)    \
	{                                                       \
		writer_register(&writer_##ID);                  \
	}

void writer_register(struct writer *writer);

#endif /* IO_OUTPUT_H */
