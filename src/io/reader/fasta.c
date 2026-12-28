#include "io/reader.h"

#include <print.h>
#include <strings.h>

static const char *EXTS[] = {
	"fasta", "fa", "fas", "fna", "ffn", "faa", "frn", "mpfa", nullptr,
};

static enum reader_result read_fasta(struct reader r, struct input *in)
{
	pverbm("Trying out FASTA reader");
	const char **ext = EXTS;
	for (; *ext; ext++) {
		if (strcasecmp(*ext, r.ext) == 0)
			break;
	}
	if (!*ext)
		return READER_UNSUPPORTED;

	pverbl("Using FASTA reader");
	const u8 *p = r.file;
	const u8 *end = r.fend;
	if (*p != '>') {
		perr("Data before first header");
		return READER_ERROR;
	}

	u8 table[UINT8_MAX + 1];
	reader_table(table);
	table['>'] = CH_END;

	u8 *w = r.file;
	while (p < end) {
		while (p < end && *p != '\n' && *p != '\r')
			p++;
		while (p < end && (*p == '\n' || *p == '\r'))
			p++;
		if (p >= end) {
			perr("Last header has no data");
			return READER_ERROR;
		}

		u8 *seq = w;
		for (; p < end; p++) {
			u8 c = table[*p];
			if (__builtin_expect(c >= CH_LETTER, 1)) {
				*w++ = c;
				continue;
			}
			if (c == CH_SKIP)
				continue;
			if (c == CH_END)
				break;
			if (c == CH_BAD)
				perr("Sequence #%u is invalid", in->num + 1);
			else
				perr("Sequence #%u is corrupted", in->num + 1);
			return READER_ERROR;
		}
		if (!reader_push(in, (u32)(w - seq)))
			return READER_ERROR;
		*w++ = '\0';
	}
	pverb("FASTA parsing finished successfuly");
	return READER_SUCCESS;
}

READER_REGISTER(fasta, read_fasta);
