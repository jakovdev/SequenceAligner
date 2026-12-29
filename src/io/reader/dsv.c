#include "io/reader.h"

#include <print.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "util/benchmark.h"
#include "util/macros.h"

static const struct dsv_pair {
	const char *ext;
	u8 delimiter;
} DSV_PAIRS[] = {
	{ "csv", ',' }, { "tsv", '\t' }, { "ssv", ';' }, { "psv", '|' }, {},
};

static const char *KEYS[] = {
	"sequence", "seq",     "protein", "dna",   "rna",
	"amino",    "peptide", "chain",	  nullptr,
};

static const u8 *dsv_skip(const u8 table[static UINT8_MAX + 1], const u8 *p,
			  const u8 *end)
{
	bool quoted = false;
	for (; p < end; p++) {
		u8 c = table[*p];
		if (c - 3u > 1u)
			continue;
		if (c == CH_QUOTE)
			quoted = !quoted;
		else if (!quoted)
			break;
	}
	return p;
}

static enum reader_result read_dsv(struct read r, struct input *in)
{
	pverbm("Trying out DSV reader");
	const struct dsv_pair *pair = DSV_PAIRS;
	for (; pair->ext; pair++) {
		if (strcasecmp(pair->ext, r.ext) == 0)
			break;
	}
	if (!pair->ext)
		return READER_UNSUPPORTED;

	pverbl("Using DSV reader");
	const u8 *p = r.file;
	const u8 *end = r.fend;
	const u8 *header_line = p;
	u8 delim = pair->delimiter;

	u8 table[UINT8_MAX + 1];
	reader_table(table);
	table[delim] = table['\n'] = table['\r'] = CH_END;
	table['"'] = CH_QUOTE;

	u32 cols = 1;
	const u8 *q = dsv_skip(table, p, end);
	while (q < end && *q == delim) {
		cols++;
		q = dsv_skip(table, q + 1, end);
	}
	usz line = q - p;

	const char **headers = malloc(byteof(headers, cols + 1) + line + cols);
	if (!headers) {
		perr("Out of memory during DSV parsing");
		return READER_ERROR;
	}
	char *buf = (char *)(headers + cols + 1);

	for (u32 col = 0; col < cols; col++) {
		q = dsv_skip(table, p, end);
		const u8 *s = p;
		u32 flen = q - s;
		if (flen >= 2 && *s == '"' && q[-1] == '"') {
			s++;
			flen -= 2;
		}
		if (!flen) {
			free(headers);
			perr("First row has empty column");
			return READER_ERROR;
		}
		memcpy(buf, s, flen);
		buf[flen] = '\0';
		headers[col] = buf;
		buf += flen + 1;
		p = q + (q < end && *q == delim);
	}
	while (p < end && (*p == '\n' || *p == '\r'))
		p++;

	u32 seq_col = UINT32_MAX;
	for (u32 col = 0; col < cols && seq_col == UINT32_MAX; col++) {
		for (const char **key = KEYS; *key; key++) {
			if (strcasecmp(headers[col], *key) == 0) {
				seq_col = col;
				break;
			}
		}
	}

	if (seq_col == UINT32_MAX) {
		bench_input_end();
		headers[cols] = "No header line! Do not skip!";
		pinfo("Under which header are sequences? Header is skipped!");
		seq_col = pchoice(headers, cols + 1, "Enter range");
		if (seq_col == cols) {
			p = header_line;
			seq_col = 0;
			if (cols > 1) {
				pinfol("Which DSV column displays a sequence?");
				seq_col = pchoice(headers, cols, "Enter range");
			}
		}
		bench_input_start();
	}
	free(headers);

	u8 *w = r.file;
	while (p < end) {
		u32 num = in->num + 1;
		for (u32 col = 0; col < seq_col; col++) {
			p = dsv_skip(table, p, end);
			if (p >= end || *p != delim) {
				perr("DSV row #%u has no sequence column", num);
				return READER_ERROR;
			}
			p++;
		}

		u8 *seq = w;
		bool quoted = false;
		for (; p < end; p++) {
			u8 c = table[*p];
			if (__builtin_expect(c >= CH_LETTER, 1)) {
				*w++ = c;
				continue;
			}
			if (c == CH_SKIP)
				continue;
			if (c == CH_QUOTE) {
				quoted = !quoted;
				continue;
			}
			if (c == CH_END) {
				if (!quoted)
					break;
				if (*p == '\n' || *p == '\r')
					continue;
				c = CH_BAD;
			}
			if (c == CH_BAD)
				perr("Sequence #%u is invalid", num);
			else
				perr("Sequence #%u is corrupted", num);
			return READER_ERROR;
		}

		for (u32 i = seq_col + 1; i < cols; i++) {
			if (p >= end || *p != delim) {
				perr("DSV row #%u has too few columns", num);
				return READER_ERROR;
			}
			p = dsv_skip(table, p + 1, end);
		}
		if (p < end && *p == delim) {
			perr("DSV row #%u has too many columns", num);
			return READER_ERROR;
		}

		while (p < end && (*p == '\n' || *p == '\r'))
			p++;
		if (!reader_push(in, (u32)(w - seq)))
			return READER_ERROR;
		*w++ = '\0';
	}
	pverb("DSV parsing finished successfuly");
	return READER_SUCCESS;
}

READER_REGISTER(dsv, read_dsv);
