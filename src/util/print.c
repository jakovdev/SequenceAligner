#define PRINT_IMPLEMENTATION
#include <print.h>

#include <args.h>

ARGS_EXTERN(disable_progress);

ARGUMENT(disable_detail) = {
	.set = &print_nodetail,
	.help = "Disable detailed printing",
	.lopt = "no-detail",
	.opt = 'D',
	.help_order = ARG_ORDER_AFTER(&disable_progress),
};

ARGUMENT(force) = {
	.set = &print_force,
	.help = "Force proceed without user prompts (for CI)",
	.lopt = "force-proceed",
	.opt = 'F',
	.help_order = ARG_ORDER_AFTER(&disable_detail),
};

ARGUMENT(quiet) = {
	.set = &print_quiet,
	.help = "Suppress all non-error printing",
	.lopt = "quiet",
	.opt = 'Q',
	.help_order = ARG_ORDER_AFTER(&force),
};

ARGUMENT(verbose) = {
	.set = &print_verbose,
	.help = "Enable verbose printing",
	.lopt = "verbose",
	.opt = 'V',
	.help_order = ARG_ORDER_AFTER(&quiet),
};
