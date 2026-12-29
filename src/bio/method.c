#include "bio/method.h"

#include <args.h>
#include <print.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

s32 GAP_OPN;
s32 GAP_EXT;

static struct aligner *aligners, **aligners_tail = &aligners;
const struct aligner *ALIGNER;
const struct aligner *aligner_find(const char *s)
{
	for (const struct aligner *a = aligners; a; a = a->next) {
		if (strcasecmp(s, a->arg) == 0 || strcasecmp(s, a->name) == 0)
			return a;
	}
	return nullptr;
}

static char help[512] = "Alignment method\n";
void aligner_register(struct aligner *a)
{
	*aligners_tail = a;
	aligners_tail = &a->next;
	usz len = strlen(help);
	snprintf(help + len, sizeof(help) - len, "  %s: %s\n", a->name, a->arg);
}

static struct arg_callback parse_align(const char *str, void *)
{
	ALIGNER = aligner_find(str);
	return ALIGNER ? ARG_VALID() : ARG_INVALID("Invalid alignment method");
}

static struct arg_callback validate_align(void)
{
	return ALIGNER->validate ? ALIGNER->validate() : ARG_VALID();
}

static void print_align(void)
{
	pinfom("Method: %s", ALIGNER->name);
}

ARGS_EXTERN(substitution_matrix);
ARGS_DECLARE(gap_extend);

ARGUMENT(align_method) = {
	.opt = 'a',
	.lopt = "align",
	.help = help,
	.param = "METHOD",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.parse_callback = parse_align,
	.validate_callback = validate_align,
	.validate_phase = ARG_CALLBACK_IF_SET,
	.validate_order = ARG_ORDER_AFTER(&gap_extend),
	.action_callback = print_align,
	.action_order = ARG_ORDER_AFTER(&substitution_matrix),
	.help_order = ARG_ORDER_AFTER(&substitution_matrix),
};

ARG_PARSE_L(parse_gap_value, 10, s32, -(s32), 0 <= val && val <= INT32_MAX,
	    "Gap values must be positive integers")

static struct arg_callback validate_gap_extend(void)
{
	if (!ALIGNER)
		return ARG_VALID();
	if (ALIGNER->gap == AFFINE) {
		if (!*gap_extend.set)
			return ARG_INVALID("Required for affine methods");
		return ARG_VALID();
	}
	if (*gap_extend.set || GAP_EXT)
		return ARG_INVALID("Cannot be set for linear methods");
	GAP_EXT = GAP_OPN;
	return ARG_VALID();
}

static void print_gap_value(void)
{
	if (ALIGNER->gap == LINEAR)
		pinfom("Gap penalty: %d", GAP_OPN);
	else if (ALIGNER->gap == AFFINE)
		pinfom("Gap open: %d, extend: %d", GAP_OPN, GAP_EXT);
}

ARGUMENT(gap_open) = {
	.opt = 's',
	.lopt = "gap-open",
	.help = "Gap open penalty\n  Linear: per residue penalty\n  Formula: {open + (L-1) * extend}",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.dest = &GAP_OPN,
	.parse_callback = parse_gap_value,
	.action_callback = print_gap_value,
	.action_order = ARG_ORDER_AFTER(&align_method),
	.help_order = ARG_ORDER_AFTER(&align_method),
};

ARGUMENT(gap_extend) = {
	.opt = 'e',
	.lopt = "gap-extend",
	.help = "Affine gap extend penalty",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_SOMETIME,
	.dest = &GAP_EXT,
	.parse_callback = parse_gap_value,
	.validate_callback = validate_gap_extend,
	.validate_order = ARG_ORDER_AFTER(&substitution_matrix),
};
