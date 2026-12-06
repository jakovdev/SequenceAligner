// SPDX-License-Identifier: MIT
/* author: Jakov Dragičević (github:jakovdev)
 * copyright: MIT License
 *
 * In main(), call args_parse(), args_validate(), args_actions().
 * Define ARGS_IMPLEMENTATION in exactly one .c file before including args.h
 * Defines with #ifndef can be changed by defining them before including args.h
 *
 * Overrideable defines (source unique):
 *   - ARG_ERR
 * Overrideable defines (ARGS_IMPLEMENTATION source only):
 *   - ARGS_STR_PREPAD ARGS_PARAM_OFFSET ARGS_HELP_OFFSET
 *   - args_po args_pe args_pd args_pi args_abort
 *   - ARGS_IMPLICIT_SETS ARG_STR_MAX_CALLS ARG_STR_BUF_SIZE
 *
 * Only options (like in getopt) are supported for now, so no positional args.
 * C++ works except with relation macros. Set those fields by hand.
 * Documentation ends at `End of documentation`.
 *
 * Example:

#define ARGS_IMPLEMENTATION
#include "args.h"

static bool my_flag;

static void print_my_flag(void)
{
    printf("Hello from my_flag!\n");
}

ARGUMENT(my_flag) = {
    .set = &my_flag,
    .action_callback = print_my_flag,
    .action_phase = ARG_CALLBACK_IF_SET,
    .help = "Enable my flag",
    .lopt = "my-flag",
    .opt = 'f',
};

int main(int argc, char **argv)
{
    if (!args_parse(argc, argv) || !args_validate())
        return 1;
    args_actions();
    printf("My flag is %s\n", my_flag ? "enabled" : "disabled");
    return 0;
}

 * $ ./my_program
 * My flag is disabled
 * $ ./my_program -f
 * Hello from my_flag!
 * My flag is enabled
 */

#ifndef ARGS_H_
#define ARGS_H_

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>

/* Creates an argument from any source file: ARGUMENT(name) = {...}; */
#ifndef __cplusplus
#define ARGUMENT(name)                          \
	ARG_DECLARE(name);                      \
	_ARGS_CONSTRUCTOR(_arg_register_##name) \
	{                                       \
		_args_register(ARG(name));      \
	}                                       \
	ARG_DECLARE(name)
#else
#define ARGUMENT(name)                          \
	ARG_EXTERN(name);                       \
	_ARGS_CONSTRUCTOR(_arg_register_##name) \
	{                                       \
		_args_register(ARG(name));      \
	}                                       \
	ARG_DECLARE(name)
#endif

enum arg_requirement {
	ARG_OPTIONAL,
	ARG_REQUIRED, /* Must be given, unless conflicting arg is set */
	ARG_SOMETIME, /* Use relations/callbacks to enforce */
	ARG_HIDDEN, /* Optional, not shown in help */
};

enum arg_parameter {
	ARG_PARAM_NONE, /* Argument is a flag, parse_callback gets str = NULL */
	ARG_PARAM_REQUIRED, /* Takes a value, str is never NULL */
	ARG_PARAM_OPTIONAL, /* Value may be missing, str can be NULL */
};

/* Parses argv and runs parse callbacks, returns false on any error */
bool args_parse(int argc, char *argv[]);

/* Return type of parse/validate callbacks, error is NULL on success */
struct arg_callback {
	const char *error;
};

/* Return these from callbacks, msg is shown to the user */
#define ARG_INVALID(msg) ((struct arg_callback){ .error = msg })
#define ARG_VALID() ((struct arg_callback){ .error = NULL })

/* Custom callbacks example:

enum color { RED, GREEN };
static enum color screen_color;
static bool green_only_screen; // detected after parse, but not an argument

static struct arg_callback parse_color(const char *str, void *dest)
{
    if (strcmp(str, "red") == 0)
        *(enum color *)dest = RED;
    else if (strcmp(str, "green") == 0)
        *(enum color *)dest = GREEN;
    else // --color: Must be red or green
        return ARG_INVALID("Must be red or green");
    return ARG_VALID();
}

static struct arg_callback validate_color(void)
{
    if (screen_color == RED && green_only_screen)
        return ARG_INVALID("red can't be used with green only screen");
    return ARG_VALID();
}

ARGUMENT(color) = {
    .dest = &screen_color,
    .parse_callback = parse_color,
    .validate_callback = validate_color,
    .validate_phase = ARG_CALLBACK_IF_SET,
    .param_req = ARG_PARAM_REQUIRED,
    .param = "COLOR",
    .lopt = "color",
};

 */

/* Base for ARG_PARSER, e.g. ARG_BASE(10). */
#define ARG_BASE(N) , N

/* Generates a parse_callback that converts the string with strto() and
 * stores it in dest. Fails on bad input, overflow, or when cond is true.
 * Use `val` in cond to e.g. check ranges. Empty err falls back to ARG_ERR.
 * Use the ARG_PARSE_* wrappers below for standard strto functions.
 * For strto function that have no base parameter, leave ARG_BASE empty */
#define ARG_PARSER(name, strto, ARG_BASE, strto_t, dest_t, CAST, cond, err)    \
	static struct arg_callback name(const char *str, void *dest)           \
	{                                                                      \
		errno = 0;                                                     \
		char *end = NULL;                                              \
		strto_t val = strto(str, &end ARG_BASE);                       \
		if (end == str || *end != '\0' || errno == ERANGE || (cond))   \
			return ARG_INVALID((err) && *(err) ? (err) : ARG_ERR); \
		*(dest_t *)dest = CAST val;                                    \
		return ARG_VALID();                                            \
	}

#ifndef ARG_ERR
/* Default ARG_INVALID error message in ARG_PARSER */
#define ARG_ERR "Invalid value"
#endif

/* Ready-made parsers, these do not take ARG_BASE:
 *   ARG_PARSE_L/LL/UL/ULL(name, base, dest_t, CAST, cond, err)
 *   ARG_PARSE_F/D(name, dest_t, CAST, cond, err)
 *
 * Example:

static int port;
ARG_PARSE_L(parse_port, 10, int, (int), val < 1 || val > 65535,
            "Must be 1-65535")
ARGUMENT(port) = {
    .dest = &port,
    .parse_callback = parse_port,
    .param_req = ARG_PARAM_REQUIRED,
    .param = "PORT",
    .lopt = "port",
};

 */
#define ARG_PARSE_L(name, base, dest_t, CAST, cond, err) \
	ARG_PARSER(name, strtol, ARG_BASE(base), long, dest_t, CAST, cond, err)

#define ARG_PARSE_LL(name, base, dest_t, CAST, cond, err)                  \
	ARG_PARSER(name, strtoll, ARG_BASE(base), long long, dest_t, CAST, \
		   cond, err)

#define ARG_PARSE_UL(name, base, dest_t, CAST, cond, err)                      \
	ARG_PARSER(name, strtoul, ARG_BASE(base), unsigned long, dest_t, CAST, \
		   cond, err)

#define ARG_PARSE_ULL(name, base, dest_t, CAST, cond, err)                     \
	ARG_PARSER(name, strtoull, ARG_BASE(base), unsigned long long, dest_t, \
		   CAST, cond, err)

#define ARG_PARSE_F(name, dest_t, CAST, cond, err) \
	ARG_PARSER(name, strtof, , float, dest_t, CAST, cond, err)

#define ARG_PARSE_D(name, dest_t, CAST, cond, err) \
	ARG_PARSER(name, strtod, , double, dest_t, CAST, cond, err)

/* The argc/argv given to args_parse */
struct args_raw {
	int c;
	char **v;
};

/* Declares argr. Not needed in implementer (source with ARGS_IMPLEMENTATION) */
#define ARGS_EXTERN_ARGS_RAW extern struct args_raw argr

/* Prints the help text for your custom help argument:
 *   {usage}{bin}{hint}{req}<required args>{opt}<optional args>
 *
 * Since there's no built in help argument, you must create one. Example:

static struct arg_callback parse_help(const char *str, void *dest)
{
    (void)str, (void)dest;
    ARGS_EXTERN_ARGS_RAW;
    args_help_print("Usage: ", argr.v[0], " [OPTIONS]\n",
                    "\nRequired:\n", "\nOptional:\n");
    exit(EXIT_SUCCESS);
}

ARGUMENT(help) = {
    .parse_callback = parse_help,
    .help = "Display this help message",
    .lopt = "help",
    .opt = 'h',
};

 */
void args_help_print(const char *usage, const char *bin, const char *hint,
		     const char *req, const char *opt);

/* Check required args, relations and validate callbacks after args_parse */
bool args_validate(void);

/* Run action callbacks after args_validate succeeds */
void args_actions(void);

/* When will validate_callback/action_callback run, based on if arg is set */
enum arg_callback_phase {
	ARG_CALLBACK_ALWAYS,
	ARG_CALLBACK_IF_SET,
	ARG_CALLBACK_IF_UNSET,
};

/* Address of an argument made with ARGUMENT(name) */
#define ARG(name) &_arg_##name

/* Forward declares an argument defined later in the same file */
#define ARG_DECLARE(name) struct argument _arg_##name

/* Declares an argument defined in another file */
#define ARG_EXTERN(name) extern struct argument _arg_##name

/* When a relation is checked (args_parse or args_validate) */
enum arg_relation_phase {
	ARG_RELATION_PARSE, /* Only sees args given earlier by user */
	ARG_RELATION_VALIDATE_ALWAYS,
	ARG_RELATION_VALIDATE_SET,
	ARG_RELATION_VALIDATE_UNSET,
};

/* Relations go inside ARGUMENT(). Arguments they reference must be declared
 * first with ARG_DECLARE or ARG_EXTERN. Example:

ARG_EXTERN(foo);
ARG_EXTERN(bar);
ARGUMENT(baz) = {
    .lopt = "baz",
    ARG_DEPENDS(ARG_RELATION_PARSE, ARG(foo)),
    ARG_CONFLICTS(ARG_RELATION_VALIDATE_SET, ARG(bar)),
};

 */

/* The listed args must be set when this one is */
#define ARG_DEPENDS(relation_phase, ...)                           \
	._.deps_phase = relation_phase,                            \
	._.deps = (struct argument *[]){ __VA_ARGS__, NULL },      \
	._.deps_n = sizeof((struct argument *[]){ __VA_ARGS__ }) / \
		    sizeof(struct argument *)

/* The listed args can't be set with this one and ignores ARG_REQUIRED */
#define ARG_CONFLICTS(relation_phase, ...)                         \
	._.cons_phase = relation_phase,                            \
	._.cons = (struct argument *[]){ __VA_ARGS__, NULL },      \
	._.cons_n = sizeof((struct argument *[]){ __VA_ARGS__ }) / \
		    sizeof(struct argument *)

/* Setting this arg also sets the listed ones (unless already set). They get
 * this arg's string, or one from ARG_SUBSTRINGS. A subset that needs a
 * param needs a parent that requires one, or a custom string. Example:

ARGUMENT(a) = { // arg a
    ARG_SUBSETS(ARG(b), ARG(c)), // also sets arg b and arg c
    ARG_SUBSTRINGS(ARG_SUBPASS, "out.txt"), // b: a's string, c: "out.txt"
};

 */
#define ARG_SUBSETS(...)                                           \
	._.subs = (struct argument *[]){ __VA_ARGS__, NULL },      \
	._.subs_n = sizeof((struct argument *[]){ __VA_ARGS__ }) / \
		    sizeof(struct argument *)

/* Strings for ARG_SUBSETS, one per subset */
#define ARG_SUBSTRINGS(...) \
	._.subs_strs = ((const char *[]){ __VA_ARGS__, NULL })

/* In ARG_SUBSTRINGS: pass on the parent's string */
#define ARG_SUBPASS ((const char *)-1)

/* Order of the help, validate and action lists. Puts this arg first */
#define ARG_ORDER_FIRST ((struct argument *)-1)

/* Put this arg after another, e.g. .help_order = ARG_ORDER_AFTER(ARG(foo)) */
#define ARG_ORDER_AFTER(arg) (arg)

/* Only initialize the fields you need with ARGUMENT(foo) = { ... } */
struct argument {
	/* Set to true when the arg is given, auto-allocated if needed */
	bool *set;

	/* Passed to parse_callback, e.g. the variable to store into */
	void *dest;

	/* Called with the user's value, return ARG_VALID() or ARG_INVALID(msg).
	 * str is NULL when there is no value, dest is NULL if uninitialized. */
	struct arg_callback (*parse_callback)(const char *str, void *dest);

	/* Called by args_validate, for your own checks */
	struct arg_callback (*validate_callback)(void);

	/* Called by args_actions, for your custom side effects */
	void (*action_callback)(void);

	enum arg_requirement arg_req; /* see enumerators */
	enum arg_parameter param_req; /* see enumerators */
	enum arg_callback_phase validate_phase; /* see enumerators */
	enum arg_callback_phase action_phase; /* see enumerators */

	/* ARG_ORDER_FIRST/AFTER, NULL = last, ties follow link order */
	struct argument *validate_order;
	struct argument *action_order;
	struct argument *help_order;

	const char *help; /* Help text, use "\n" for multiple lines */
	const char *param; /* After option, required if param_req isn't NONE */
	const char *lopt; /* Long option, required if no opt */
	char opt; /* Short option, required if no lopt */
	/* Example help:
	 *   "  -z, --compression N    Compression level [0-9]"
	    .opt = 'z',
	    .lopt = "compression",
	    .help = "Compression level [0-9]",
	    .param = "N",
	    .param_req = ARG_PARAM_REQUIRED,
	 */

	/* Don't modify/initialize directly unless you're using C++ */
	struct {
		struct argument *next_args; /* NULL */
		struct argument *next_help; /* NULL */
		struct argument *next_validate; /* NULL */
		struct argument *next_action; /* NULL */
		struct argument **deps; /* ARG_DEPENDS */
		size_t deps_n; /* ARG_DEPENDS */
		struct argument **cons; /* ARG_CONFLICTS */
		size_t cons_n; /* ARG_CONFLICTS */
		struct argument **subs; /* ARG_SUBSETS */
		const char **subs_strs; /* ARG_SUBSTRINGS */
		size_t subs_n; /* ARG_SUBSETS */
		size_t help_len; /* 0 */
		enum arg_relation_phase deps_phase; /* ARG_DEPENDS */
		enum arg_relation_phase cons_phase; /* ARG_CONFLICTS */
		bool valid; /* false */
	} _;
};

#endif /* ARGS_H_ */
#if defined(ARGS_IMPLEMENTATION) && !defined(_ARGS_IMPLEMENTED)
#define _ARGS_IMPLEMENTED

/* Below defines can be redefined before including args.h in implementer */

#ifndef ARGS_STR_PREPAD
/* Spaces before each option in help */
#define ARGS_STR_PREPAD (2)
#elif ARGS_STR_PREPAD < 0
#error ARGS_STR_PREPAD cannot be negative
#endif

#ifndef ARGS_PARAM_OFFSET
/* Spaces between an option and its param in help */
#define ARGS_PARAM_OFFSET (1)
#elif ARGS_PARAM_OFFSET < 1
#error ARGS_PARAM_OFFSET must be at least 1 for proper formatting
#endif

#ifndef ARGS_HELP_OFFSET
/* Spaces between the longest option and the help text */
#define ARGS_HELP_OFFSET (4)
#elif ARGS_HELP_OFFSET < 1
#error ARGS_HELP_OFFSET must be at least 1 for proper formatting
#endif

#ifndef args_po
/* Normal output in args_help_print */
#define args_po(...) printf(__VA_ARGS__)
#endif /* args_po */

#ifndef args_pe
/* Error output when user does something wrong */
#define args_pe(...) fprintf(stderr, __VA_ARGS__)
#endif /* args_pe */

#ifndef NDEBUG /* DEBUG */
#ifndef args_pd
/* Debug output if you misconfigured something, removed if NDEBUG is defined */
#define args_pd(...) fprintf(stderr, __VA_ARGS__)
#endif /* args_pd */
#else /* RELEASE */
#undef args_pd
#define args_pd(...)
#endif /* NDEBUG */

#ifndef args_pi
/* Fallback print after misconfiguration, hint to disable NDEBUG */
#define args_pi(arg) args_pe("Internal error for %s\n", arg_str(arg))
#endif /* args_pi */

#ifndef args_abort
/* Called after args_pd/args_pi if something is misconfigured */
#define args_abort() abort()
#endif /* args_abort */

#ifndef ARGS_IMPLICIT_SETS
/* Max number of automatically allocated set flags */
#define ARGS_IMPLICIT_SETS (64)
#elif ARGS_IMPLICIT_SETS < 1
#error ARGS_IMPLICIT_SETS must be at least 1 for defined behavior
#endif

/* End of documentation */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct args_raw argr = { 0 };

static struct argument *args;
static struct argument *help;
static struct argument *validate;
static struct argument *action;

#define for_each_arg(a, list) \
	for (struct argument *a = (list); a; a = (a)->_.next_##list)

#define for_each_rel(a, rel, var)                                  \
	for (size_t var##i = 0; var##i < (a)->_.rel##_n; var##i++) \
		for (struct argument *var = (a)->_.rel[var##i]; var; var = NULL)

static size_t args_num;
static size_t longest;

#ifndef ARG_STR_MAX_CALLS
#define ARG_STR_MAX_CALLS (2)
#endif

#ifndef ARG_STR_BUF_SIZE
#define ARG_STR_BUF_SIZE (4096)
#endif

static const char *arg_str(const struct argument *a)
{
	if (!a)
		return "<null-arg>";

	static char buf[ARG_STR_MAX_CALLS][ARG_STR_BUF_SIZE];
	static size_t i = 0;

	if (a->opt && a->lopt)
		snprintf(buf[i], sizeof(buf[i]), "-%c, --%s", a->opt, a->lopt);
	else if (a->opt) /* TODO: Handle case where every arg has no lopt */
		snprintf(buf[i], sizeof(buf[i]), "-%c     ", a->opt);
	else if (a->lopt)
		snprintf(buf[i], sizeof(buf[i]), "    --%s", a->lopt);
	else
		return "<invalid-arg>";

	i = 1 - i;
	return buf[1 - i];
}

static void arg_set_new(struct argument *a)
{
	static bool sets[ARGS_IMPLICIT_SETS] = { 0 };
	static size_t sets_n = 0;

	if (sets_n >= ARGS_IMPLICIT_SETS) {
		args_pd("ARGS_IMPLICIT_SETS exceeded, try increasing it\n");
		args_pi(a);
		args_abort();
	}

	a->set = &sets[sets_n++];
}

void _args_register(struct argument *a)
{
	if (!a) {
		args_pd("Cannot register %s\n", arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (!a->opt && !a->lopt) {
		args_pd("%s must have an option\n", arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (a->_.valid) {
		args_pd("%s has internals pre-set\n", arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (a->param_req != ARG_PARAM_NONE && !a->param) {
		args_pd("%s requires parameter but has no .param\n",
			arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (a->param_req != ARG_PARAM_NONE && !a->parse_callback) {
		args_pd("%s has .param but has no .parse_callback\n",
			arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (a->validate_phase != ARG_CALLBACK_ALWAYS && !a->validate_callback) {
		args_pd("%s has .validate_phase but has no .validate_callback\n",
			arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (a->action_phase != ARG_CALLBACK_ALWAYS && !a->action_callback) {
		args_pd("%s has .action_phase but has no .action_callback\n",
			arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (a->arg_req == ARG_SOMETIME && !a->_.deps && !a->_.cons &&
	    !a->validate_callback) {
		args_pd("%s has no dependencies, conflicts, or validator\n",
			arg_str(a));
		args_pi(a);
		args_abort();
	}

	if (!a->set) {
		bool needs_set = false;
		if (a->param_req != ARG_PARAM_NONE)
			needs_set = true;
		if (a->arg_req != ARG_OPTIONAL && a->arg_req != ARG_HIDDEN)
			needs_set = true;
		if (a->validate_phase != ARG_CALLBACK_ALWAYS ||
		    a->action_phase != ARG_CALLBACK_ALWAYS)
			needs_set = true;
		if (a->_.deps || a->_.cons || a->_.subs)
			needs_set = true;
		if (needs_set)
			arg_set_new(a);
	}

	size_t ndeps = 0;
	size_t ncons = 0;
	size_t nsubs = 0;

	if (!a->_.deps) {
		if (a->_.deps_n > 0) {
			args_pd("%s has deps_n=%zu but deps=NULL\n", arg_str(a),
				a->_.deps_n);
			args_pd("Add dependencies using ARG_DEPENDS()\n");
			args_pi(a);
			args_abort();
		}

		if (a->_.deps_phase != ARG_RELATION_PARSE) {
			args_pd("%s has relation phase but no dependencies\n",
				arg_str(a));
			args_pi(a);
			args_abort();
		}

		goto arg_no_deps;
	}

	while (a->_.deps[ndeps])
		ndeps++;

	if (ndeps != a->_.deps_n) {
		args_pd("%s deps_n=%zu but actual is %zu\n", arg_str(a),
			a->_.deps_n, ndeps);
		args_pd("Add dependencies using ARG_DEPENDS()\n");
		args_pi(a);
		args_abort();
	}

	for_each_rel(a, deps, dep) {
		if (!dep) {
			args_pd("%s NULL deps[%zu]\n", arg_str(a), depi);
			args_pi(a);
			args_abort();
		}

		if (dep == a) {
			args_pd("%s depends on itself\n", arg_str(a));
			args_pi(a);
			args_abort();
		}

		if (!dep->set)
			arg_set_new(dep);
	}

arg_no_deps:
	if (!a->_.cons) {
		if (a->_.cons_n > 0) {
			args_pd("%s cons_n=%zu but cons=NULL\n", arg_str(a),
				a->_.cons_n);
			args_pd("Add conflicts using ARG_CONFLICTS()\n");
			args_pi(a);
			args_abort();
		}

		if (a->_.cons_phase != ARG_RELATION_PARSE) {
			args_pd("%s has relation phase but no conflicts\n",
				arg_str(a));
			args_pi(a);
			args_abort();
		}

		goto arg_no_cons;
	}

	while (a->_.cons[ncons])
		ncons++;

	if (ncons != a->_.cons_n) {
		args_pd("%s cons_n=%zu but actual is %zu\n", arg_str(a),
			a->_.cons_n, ncons);
		args_pd("Add conflicts using ARG_CONFLICTS()\n");
		args_pi(a);
		args_abort();
	}

	for_each_rel(a, cons, con) {
		if (!con) {
			args_pd("%s NULL cons[%zu]\n", arg_str(a), coni);
			args_pi(a);
			args_abort();
		}

		if (con == a) {
			args_pd("%s conflicts itself\n", arg_str(a));
			args_pi(a);
			args_abort();
		}

		if (!con->set)
			arg_set_new(con);

		for_each_rel(a, deps, dep) {
			if (dep != con)
				continue;

			args_pd("%s both depends and conflicts %s\n",
				arg_str(a), arg_str(con));
			args_pi(a);
			args_abort();
		}
	}

arg_no_cons:
	if (!a->_.subs) {
		if (a->_.subs_n > 0) {
			args_pd("%s subs_n=%zu but subs=NULL\n", arg_str(a),
				a->_.subs_n);
			args_pd("Specify subsets using ARG_SUBSETS()\n");
			args_pi(a);
			args_abort();
		}

		if (a->_.subs_strs) {
			args_pd("%s has subs_strs but no subsets\n",
				arg_str(a));
			args_pi(a);
			args_abort();
		}

		goto arg_no_subs;
	}

	while (a->_.subs[nsubs])
		nsubs++;

	if (nsubs != a->_.subs_n) {
		args_pd("%s subs_n=%zu but actual is %zu\n", arg_str(a),
			a->_.subs_n, nsubs);
		args_pd("Specify subset args using ARG_SUBSETS()\n");
		args_pi(a);
		args_abort();
	}

	if (a->_.subs_strs) {
		size_t nsstrs = 0;
		while (a->_.subs_strs[nsstrs])
			nsstrs++;

		if (nsstrs != a->_.subs_n) {
			args_pd("%s subs_n=%zu but subs_strs has %zu entries\n",
				arg_str(a), a->_.subs_n, nsstrs);
			args_pd("Both lists must be the same size\n");
			args_pi(a);
			args_abort();
		}
	}

	for_each_rel(a, subs, sub) {
		if (sub == a) {
			args_pd("%s subsets itself\n", arg_str(a));
			args_pi(a);
			args_abort();
		}

		if (!sub->set)
			arg_set_new(sub);

		if (a->param_req != ARG_PARAM_REQUIRED &&
		    sub->param_req == ARG_PARAM_REQUIRED &&
		    (!a->_.subs_strs || a->_.subs_strs[subi] == ARG_SUBPASS)) {
			args_pd("%s requires param but superset %s might not and has no custom string\n",
				arg_str(sub), arg_str(a));
			args_pi(a);
			args_abort();
		}

		if (!a->set)
			arg_set_new(a);

		for_each_rel(a, cons, con) {
			if (con == sub) {
				args_pd("%s both supersets and conflicts %s\n",
					arg_str(a), arg_str(sub));
				args_pi(a);
				args_abort();
			}
		}

		for_each_rel(sub, deps, dep) {
			if (dep == a) {
				args_pd("%s supersets %s but also depends on it\n",
					arg_str(a), arg_str(sub));
				args_pi(a);
				args_abort();
			}
		}
	}

arg_no_subs:
	for_each_arg(c, args) {
		if ((a->opt && c->opt && a->opt == c->opt) ||
		    (a->lopt && c->lopt && strcmp(a->lopt, c->lopt) == 0)) {
			args_pd("%s same opts as %s\n", arg_str(a), arg_str(c));
			args_pi(a);
			args_abort();
		}
	}

#define args_insert(list)                \
	do {                             \
		a->_.next_##list = list; \
		list = a;                \
	} while (0);

	args_insert(args);
	args_insert(help);
	args_insert(validate);
	args_insert(action);
#undef args_insert

	size_t len = ARGS_STR_PREPAD + strlen(arg_str(a));
	if (a->param)
		len += ARGS_PARAM_OFFSET + strlen(a->param);
	size_t check = len;
	if (a->help)
		check += ARGS_HELP_OFFSET + strlen(a->help);
	if (check >= ARG_STR_BUF_SIZE) {
		args_pd("%s combined opt, lopt, help string too long: %zu chars\n",
			arg_str(a), check);
		args_pi(a);
		args_abort();
	}
	a->_.help_len = len;
	if (len > longest)
		longest = len;

	a->_.valid = true;
	args_num++;
}

static bool arg_process(struct argument *a, const char *str)
{
	if (!a->_.valid) {
		args_pd("%s has internals pre-set\n", arg_str(a));
		args_pd("Please register arguments using ARGUMENT()\n");
		args_pi(a);
		args_abort();
	}

	if (a->set && *a->set) {
		args_pe("Argument %s specified multiple times\n", arg_str(a));
		return false;
	}

	if (a->parse_callback) {
		struct arg_callback ret = a->parse_callback(str, a->dest);
		if (ret.error) {
			args_pe("%s: %s\n", arg_str(a), ret.error);
			return false;
		}
	}

	if (a->_.deps_phase == ARG_RELATION_PARSE) {
		for_each_rel(a, deps, dep) {
			if (!*dep->set) {
				args_pe("%s requires %s to be set first\n",
					arg_str(a), arg_str(dep));
				return false;
			}
		}
	}

	if (a->_.cons_phase == ARG_RELATION_PARSE) {
		for_each_rel(a, cons, con) {
			if (*con->set) {
				args_pe("%s conflicts with %s\n", arg_str(a),
					arg_str(con));
				return false;
			}
		}
	}

	if (a->set)
		*a->set = true;

	for_each_rel(a, subs, sub) {
		if (*sub->set)
			continue;

		const char *sub_str = str;
		if (a->_.subs_strs && a->_.subs_strs[subi] &&
		    a->_.subs_strs[subi] != ARG_SUBPASS)
			sub_str = a->_.subs_strs[subi];

		if (!arg_process(sub, sub_str))
			return false;
	}

	return true;
}

static bool arg_option(const char *token)
{
	if (!token || token[0] != '-' || token[1] == '\0')
		return false;

	if (strcmp(token, "--") == 0)
		return true;

	if (token[1] == '-') {
		const char *name = token + 2;
		const char *eq = strchr(name, '=');
		size_t name_len = eq ? (size_t)(eq - name) : strlen(name);
		for_each_arg(c, args) {
			if (c->lopt && strncmp(c->lopt, name, name_len) == 0 &&
			    c->lopt[name_len] == '\0')
				return true;
		}

		return false;
	}

	for_each_arg(c, args) {
		if (c->opt && c->opt == token[1])
			return true;
	}

	return false;
}

static bool arg_parse_lopt(int *i)
{
	char *arg = argr.v[*i];
	char *name = arg + 2;
	char *value = strchr(name, '=');
	size_t name_len = value ? (size_t)(value - name) : strlen(name);
	if (value)
		value++;

	struct argument *a = NULL;
	for_each_arg(c, args) {
		if (c->lopt && strncmp(c->lopt, name, name_len) == 0 &&
		    c->lopt[name_len] == '\0') {
			a = c;
			break;
		}
	}

	if (!a) {
		args_pe("Unknown: --%.*s\n", (int)name_len, name);
		return false;
	}

	const char *str = NULL;
	if (a->param_req == ARG_PARAM_REQUIRED) {
		if (value) {
			str = value;
		} else if (*i + 1 < argr.c) {
			str = argr.v[++(*i)];
		} else {
			args_pe("--%s requires a parameter\n", a->lopt);
			return false;
		}
	} else if (a->param_req == ARG_PARAM_OPTIONAL) {
		if (value)
			str = value;
		else if (*i + 1 < argr.c && !arg_option(argr.v[*i + 1]))
			str = argr.v[++(*i)];
	} else {
		if (value) {
			args_pe("--%s does not take a parameter\n", a->lopt);
			return false;
		}
	}

	return arg_process(a, str);
}

static bool arg_parse_opt(int *i)
{
	char *arg = argr.v[*i];
	for (size_t j = 1; arg[j]; j++) {
		char opt = arg[j];

		struct argument *a = NULL;
		for_each_arg(c, args) {
			if (c->opt == opt) {
				a = c;
				break;
			}
		}

		if (!a) {
			args_pe("Unknown: -%c\n", opt);
			return false;
		}

		const char *str = NULL;
		if (a->param_req == ARG_PARAM_REQUIRED) {
			if (arg[j + 1]) {
				str = arg + j + 1;
				j = strlen(arg);
			} else if (*i + 1 < argr.c) {
				str = argr.v[++(*i)];
			} else {
				args_pe("-%c requires a parameter\n", opt);
				return false;
			}
		} else if (a->param_req == ARG_PARAM_OPTIONAL) {
			if (arg[j + 1]) {
				str = arg + j + 1;
				j = strlen(arg);
			}
		}

		if (!arg_process(a, str))
			return false;
	}
	return true;
}

bool args_parse(int argc, char *argv[])
{
	argr.c = argc;
	argr.v = argv;

#define args_reorder(list)                                                     \
	do {                                                                   \
		struct argument *roots[] = { ARG_ORDER_FIRST, NULL };          \
		struct argument **tail = &list;                                \
                                                                               \
		for_each_arg(a, args)                                          \
			a->_.next_##list = ARG_ORDER_FIRST;                    \
                                                                               \
		for (size_t r = 0; r < sizeof(roots) / sizeof(*roots); r++) {  \
			for_each_arg(a, args) {                                \
				if (a->list##_order != roots[r])               \
					continue;                              \
				*tail = a;                                     \
				tail = &a->_.next_##list;                      \
			}                                                      \
		}                                                              \
		*tail = NULL;                                                  \
                                                                               \
		for_each_arg(n, list) {                                        \
			struct argument **pos = &n->_.next_##list;             \
			for_each_arg(c, args) {                                \
				if (c->list##_order != n)                      \
					continue;                              \
				c->_.next_##list = *pos;                       \
				*pos = c;                                      \
				pos = &c->_.next_##list;                       \
			}                                                      \
		}                                                              \
                                                                               \
		for_each_arg(a, args) {                                        \
			if (a->_.next_##list != ARG_ORDER_FIRST)               \
				continue;                                      \
			args_pd("%s has invalid / circular " #list "_order\n", \
				arg_str(a));                                   \
			args_pi(a);                                            \
			args_abort();                                          \
		}                                                              \
	} while (0)
	args_reorder(help);
	args_reorder(validate);
	args_reorder(action);
#undef args_order

	bool success = true;

	for (int i = 1; i < argr.c; i++) {
		char *arg = argr.v[i];

		if (strcmp(arg, "--") == 0)
			break;

		if (arg[0] != '-')
			continue;

		if (arg[1] == '\0')
			continue;

		if (arg[1] == '-') {
			if (!arg_parse_lopt(&i))
				success = false;
		} else {
			if (!arg_parse_opt(&i))
				success = false;
		}
	}

	return success;
}

bool args_validate(void)
{
	bool any_invalid = false;

	for_each_arg(a, validate) {
		if (!a->_.valid) {
			args_pd("%s has internals pre-set\n", arg_str(a));
			args_pd("Please register arguments using ARGUMENT()\n");
			args_pi(a);
			args_abort();
		}

		if (a->arg_req == ARG_REQUIRED && !*a->set) {
			bool any_conflict_set = false;
			for_each_rel(a, cons, con) {
				if (*con->set) {
					any_conflict_set = true;
					break;
				}
			}
			if (!any_conflict_set) {
				args_pe("Missing required argument: %s\n",
					arg_str(a));
				a->_.valid = false;
				any_invalid = true;
			}
		}

		bool should_check_deps = false;
		switch (a->_.deps_phase) {
		case ARG_RELATION_PARSE:
			break;
		case ARG_RELATION_VALIDATE_ALWAYS:
			should_check_deps = true;
			break;
		case ARG_RELATION_VALIDATE_SET:
			should_check_deps = *a->set;
			break;
		case ARG_RELATION_VALIDATE_UNSET:
			should_check_deps = !*a->set;
			break;
		default:
			args_pd("Unknown dependency relation phase in %s\n",
				arg_str(a));
			args_pi(a);
			break;
		}

		if (should_check_deps) {
			for_each_rel(a, deps, dep) {
				if (*dep->set)
					continue;
				args_pe("%s requires %s to be set\n",
					arg_str(a), arg_str(dep));
				any_invalid = true;
			}
		}

		bool should_check_cons = false;
		switch (a->_.cons_phase) {
		case ARG_RELATION_PARSE:
			break;
		case ARG_RELATION_VALIDATE_ALWAYS:
			should_check_cons = true;
			break;
		case ARG_RELATION_VALIDATE_SET:
			should_check_cons = *a->set;
			break;
		case ARG_RELATION_VALIDATE_UNSET:
			should_check_cons = !*a->set;
			break;
		default:
			args_pd("Unknown conflict relation phase in %s\n",
				arg_str(a));
			args_pi(a);
			break;
		}

		if (should_check_cons) {
			for_each_rel(a, cons, con) {
				if (!*con->set)
					continue;
				args_pe("%s conflicts with %s\n", arg_str(a),
					arg_str(con));
				any_invalid = true;
			}
		}

		if (!a->validate_callback)
			continue;

		bool should_validate = false;
		switch (a->validate_phase) {
		case ARG_CALLBACK_ALWAYS:
			should_validate = true;
			break;
		case ARG_CALLBACK_IF_SET:
			should_validate = *a->set;
			break;
		case ARG_CALLBACK_IF_UNSET:
			should_validate = !*a->set;
			break;
		default:
			args_pd("Unknown .validate_phase in %s\n", arg_str(a));
			args_pi(a);
			args_abort();
		}

		if (should_validate) {
			struct arg_callback ret = a->validate_callback();
			if (ret.error) {
				args_pe("%s: %s\n", arg_str(a), ret.error);
				any_invalid = true;
				a->_.valid = false;
			}
		}
	}

	return !any_invalid;
}

void args_actions(void)
{
	for_each_arg(a, action) {
		if (!a->action_callback)
			continue;

		bool should_act = false;
		switch (a->action_phase) {
		case ARG_CALLBACK_ALWAYS:
			should_act = true;
			break;
		case ARG_CALLBACK_IF_SET:
			should_act = *a->set;
			break;
		case ARG_CALLBACK_IF_UNSET:
			should_act = !*a->set;
			break;
		default:
			args_pd("Unknown .action_phase in %s\n", arg_str(a));
			args_pi(a);
			args_abort();
		}

		if (should_act)
			a->action_callback();
	}
}

static void arg_help_print(const struct argument *a)
{
	args_po("%*s%s", ARGS_STR_PREPAD, "", arg_str(a));
	if (a->param)
		args_po("%*s%s", ARGS_PARAM_OFFSET, "", a->param);

	if (!a->help) {
		args_po("\n");
		return;
	}

	size_t off = longest + ARGS_HELP_OFFSET;
	size_t pad = off > a->_.help_len ? off - a->_.help_len : 1;

	bool first = true;
	const char *phelp = a->help;
	while (*phelp) {
		const char *nl = strchr(phelp, '\n');
		size_t line = nl ? (size_t)(nl - phelp) : strlen(phelp);

		if (first) {
			args_po("%*s%.*s", (int)pad, "", (int)line, phelp);
			first = false;
		} else {
			args_po("\n%*s%.*s", (int)off, "", (int)line, phelp);
		}

		if (!nl)
			break;
		phelp = nl + 1;
	}

	args_po("\n");
}

void args_help_print(const char *usage, const char *bin, const char *hint,
		     const char *req, const char *opt)
{
	args_po("%s%s%s", usage, bin, hint);

	bool first = true;
	for_each_arg(a, help) {
		if (a->arg_req == ARG_OPTIONAL || a->arg_req == ARG_HIDDEN)
			continue;
		if (first) {
			args_po("%s", req);
			first = false;
		}
		arg_help_print(a);
	}

	first = true;
	for_each_arg(a, help) {
		if (a->arg_req != ARG_OPTIONAL)
			continue;
		if (first) {
			args_po("%s", opt);
			first = false;
		}
		arg_help_print(a);
	}
}

#undef for_each_arg
#undef for_each_rel

#endif /* ARGS_IMPLEMENTATION */
#ifndef ARGS_H_INTERNALS_
#define ARGS_H_INTERNALS_

/* Used by ARGUMENT, don't use directly */
void _args_register(struct argument *);

/* Function that runs before main. https://stackoverflow.com/a/2390626 */
#ifdef __cplusplus
#define _ARGS_CONSTRUCTOR(f) \
	static void f(void); \
	struct f##_t_ {      \
		f##_t_(void) \
		{            \
			f(); \
		}            \
	};                   \
	static f##_t_ f##_;  \
	static void f(void)
#elif defined(_MSC_VER) && !defined(__clang__)
#pragma section(".CRT$XCU", read)
#define _ARGS_CONSTRUCTOR2_(f, p)                                \
	static void f(void);                                     \
	__declspec(allocate(".CRT$XCU")) void (*f##_)(void) = f; \
	__pragma(comment(linker, "/include:" p #f "_")) static void f(void)
#ifdef _WIN64
#define _ARGS_CONSTRUCTOR(f) _ARGS_CONSTRUCTOR2_(f, "")
#else /* _WIN32 */
#define _ARGS_CONSTRUCTOR(f) _ARGS_CONSTRUCTOR2_(f, "_")
#endif
#else /* GCC, Clang */
#define _ARGS_CONSTRUCTOR(f)                              \
	static void f(void) __attribute__((constructor)); \
	static void f(void)
#endif

#endif /* ARGS_H_INTERNALS_ */

/*
args.h
https://github.com/jakovdev/clix/
Copyright (c) 2026 Jakov Dragičević
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
