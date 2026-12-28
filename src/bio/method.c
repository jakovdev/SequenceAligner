#include "bio/method.h"

#include <args.h>
#include <print.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

s32 GAP_PEN;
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

ARGS_EXTERN(substitution_matrix, gap_penalty);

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
	.validate_order = ARG_ORDER_AFTER(&gap_penalty),
	.action_callback = print_align,
	.action_order = ARG_ORDER_AFTER(&substitution_matrix),
	.help_order = ARG_ORDER_AFTER(&substitution_matrix),
};

ARG_PARSE_L(parse_gap_value, 10, s32, -(s32), 0 <= val && val <= INT32_MAX,
	    "Gap values must be positive integers")

static struct arg_callback validate_gap_pen(void)
{
	if (ALIGNER->gap == LINEAR)
		return ARG_VALID();
	return ARG_INVALID("Gap penalty cannot be set for non-linear methods");
}

static struct arg_callback validate_gap_affine(void)
{
	if (ALIGNER->gap == AFFINE)
		return ARG_VALID();
	return ARG_INVALID("Affine gaps cannot be set for non-affine methods");
}

static void print_gap_value(void)
{
	if (ALIGNER->gap == LINEAR)
		pinfom("Gap penalty: %d", GAP_PEN);
	else if (ALIGNER->gap == AFFINE)
		pinfom("Gap open: %d, extend: %d", GAP_OPN, GAP_EXT);
}

ARGS_DECLARE(gap_open, gap_extend);

ARGUMENT(gap_penalty) = {
	.opt = 'p',
	.lopt = "gap-penalty",
	.help = "Linear gap penalty",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.dest = &GAP_PEN,
	.parse_callback = parse_gap_value,
	.validate_callback = validate_gap_pen,
	.validate_phase = ARG_CALLBACK_IF_SET,
	.validate_order = ARG_ORDER_AFTER(&gap_open),
	.action_callback = print_gap_value,
	.action_order = ARG_ORDER_AFTER(&align_method),
	.help_order = ARG_ORDER_AFTER(&align_method),
	ARG_DEPENDS(&align_method),
	ARG_CONFLICTS(&gap_open, &gap_extend),
};

ARGUMENT(gap_open) = {
	.opt = 's',
	.lopt = "gap-open",
	.help = "Affine gap open penalty",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.dest = &GAP_OPN,
	.parse_callback = parse_gap_value,
	.validate_callback = validate_gap_affine,
	.validate_phase = ARG_CALLBACK_IF_SET,
	.validate_order = ARG_ORDER_AFTER(&substitution_matrix),
	.help_order = ARG_ORDER_AFTER(&gap_penalty),
	ARG_DEPENDS(&align_method),
	ARG_CONFLICTS(&gap_penalty),
};

ARGUMENT(gap_extend) = {
	.opt = 'e',
	.lopt = "gap-extend",
	.help = "Affine gap extend penalty",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.arg_req = ARG_REQUIRED,
	.dest = &GAP_EXT,
	.parse_callback = parse_gap_value,
	ARG_DEPENDS(&align_method),
	ARG_CONFLICTS(&gap_penalty),
};
