#include "io/input.h"

#include <args.h>
#include <limits.h>
#include <print.h>
#include <stdlib.h>
#include <string.h>

#include "bio/method.h"
#include "io/reader.h"
#include "system/os.h"
#include "util/benchmark.h"
#include "util/macros.h"

constexpr usz INPUT_META_ICAP = 4 * KiB;

static struct reader *readers, **readers_tail = &readers;
static const char *INPUT_PATH;
bool filter(struct input *);

bool sequence_length_limit(u32 len)
{
	static u64 per = UINT64_MAX;
	if (per == UINT64_MAX) {
		s32 hi = 0;
		for (u32 a = 0; a < SUB_DIM; a++)
			for (u32 b = 0; b < SUB_DIM; b++)
				hi = max(hi, SUB[a][b]);

		u64 opn = (u64)(-(s64)GAP_OPN);
		u64 ext = (u64)(-(s64)GAP_EXT);
		per = (u64)hi + 2 * max(opn, ext);
	}
	return len <= SEQ_LEN_MAX / max(per, 1);
}

void input_free(struct input *in)
{
	free_al(in->meta);
	free_al(in->seqs);
	memset(in, 0, sizeof(*in));
}

void reader_register(struct reader *reader)
{
	*readers_tail = reader;
	readers_tail = &reader->next;
}

void reader_table(u8 table[static UINT8_MAX + 1])
{
	for (u32 i = 0; i <= UINT8_MAX; i++) {
		u8 c = i >= 'a' && i <= 'z' ? i - 'a' + 'A' : i;
		if (c == '\r' || c == '\n' || c == ' ')
			table[i] = CH_SKIP;
		else if (!c || c > SCHAR_MAX)
			table[i] = CH_CORRUPT;
		else if (c < CH_LETTER || LUT[c] < 0)
			table[i] = CH_BAD;
		else
			table[i] = c;
	}
}

bool reader_push(struct input *in, u32 len)
{
	u32 n = in->num;
	if (!len) {
		perr("Sequence #%u is empty", n + 1);
		return false;
	}
	if (!sequence_length_limit(len)) {
		perr("Sequence #%u exceeds length limits", n + 1);
		return false;
	}

	usz off = 0;
	if (n)
		off = (usz)in->meta[n - 1].off + in->meta[n - 1].len + 1;
	if (off + len + 1 > UINT32_MAX) {
		perr("Length overflow after %u sequences", n + 1);
		return false;
	}

	if (n < INPUT_META_ICAP ? !n : !(n & (n - 1))) {
		usz cap = n ? n * 2 : INPUT_META_ICAP;
		struct meta *m = alloc_cl(byteof(m, cap));
		if (!m) {
			perr("Out of memory for %u sequences", n + 1);
			return false;
		}
		if (n)
			memcpy(m, in->meta, byteof(m, n));
		free_al(in->meta);
		in->meta = m;
	}

	in->meta[n] = (struct meta){ .off = (u32)off, .len = len };
	in->num = n + 1;
	in->max = max(in->max, len);
	return true;
}

bool input_load(struct input *in)
{
	bench_input_start();
	input_free(in);
	const char *path = INPUT_PATH;
	const char *name = file_name(path);
	const char *dot = strrchr(name, '.');
	if (!dot || dot == name) {
		perr("File extension not found: %s", name);
		return false;
	}

	pverb("Copying %s into memory", name);
	void *fend, *file = copy_file(path, &fend, CACHE_LINE);
	if (!file || fend - file > UINT32_MAX) {
		perr("Input file is corrupted or too large");
		return false;
	}

	pverbm("Trying out readers for %s", name);
	for (const struct reader *r = readers; r; r = r->next) {
		switch (r->read((struct read){ file, fend, dot + 1 }, in)) {
		case READER_UNSUPPORTED:
			continue;
		case READER_SUCCESS:
			goto reader_success;
		case READER_ERROR:
			free_al(file);
			input_free(in);
			return false;
		}
	}

	free_al(file);
	perr("Unsupported input file format: %s", name);
	return false;
reader_success:
	in->seqs = file;
	if (in->num < SEQ_N_MIN) {
		perr("Not enough sequences: %u (min: %u)", in->num, SEQ_N_MIN);
		input_free(in);
		return false;
	}

	if (in->num > SEQ_N_MAX) {
		perr("Too many sequences: %u (max: %u)", in->num, SEQ_N_MAX);
		input_free(in);
		return false;
	}

	bench_input_end();
	if (!filter(in)) {
		input_free(in);
		return false;
	}

	struct meta last = in->meta[in->num - 1];
	u32 sum = last.off + last.len + 1 - in->num;
	float average_length = (float)sum / (float)in->num;
	pinfo("Loaded %u sequences", in->num);
	pinfol("Average sequence length: %.2f", average_length);
	bench_input_print();
	return true;
}

static int compare_keys(const void *a, const void *b)
{
	u64 x = *(const u64 *)a, y = *(const u64 *)b;
	return (x > y) - (x < y);
}

void window_sort(const struct meta *meta, usz base, usz n, u64 *keys)
{
	for (usz k = 0; k < n; k++)
		keys[k] = (u64)meta[base + k].len << 32 | (base + k);
	qsort(keys, n, sizeof(*keys), compare_keys);
}

u8 *sequences_encode(struct input in, usz *size_out)
{
	struct meta last = in.meta[in.num - 1];
	usz bytes = (usz)last.off + last.len + 1;

	u8 lut[LUT_SIZE] = {};
	for (u32 c = 1; c < LUT_SIZE; c++)
		lut[c] = (u8)LUT[c];

	u8 *codes = malloc(bytes);
	if (!codes)
		return nullptr;
	for (usz i = 0; i < bytes; i++)
		codes[i] = lut[in.seqs[i] & (LUT_SIZE - 1)];
	if (size_out)
		*size_out = bytes;
	return codes;
}

static void print_input_path(void)
{
	pinfo("Input: %s", file_name(INPUT_PATH));
}

static struct arg_callback validate_input_path(void)
{
	return !path_file_exists(INPUT_PATH) ? ARG_INVALID("File not found") :
					       ARG_VALID();
}

ARGUMENT(input_path) = {
	.dest = &INPUT_PATH,
	.parse_callback = parse_path,
	.validate_callback = validate_input_path,
	.action_callback = print_input_path,
	.arg_req = ARG_REQUIRED,
	.param_req = ARG_PARAM_REQUIRED,
	.validate_phase = ARG_CALLBACK_IF_SET,
	.action_phase = ARG_CALLBACK_ALWAYS,
	.validate_order = ARG_ORDER_FIRST,
	.action_order = ARG_ORDER_FIRST,
	.help_order = ARG_ORDER_FIRST,
	.help = "Input file path: FASTA, DSV (.csv, .tsv, etc.)",
	.param = "FILE",
	.lopt = "input",
	.opt = 'i',
};
