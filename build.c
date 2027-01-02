/* Sequence Aligner build script.
 *
 * cc -o build build.c && ./build --help
 *
 * Clang is recommended instead of gcc for better performance.
 * Credit: @tsoding:https://github.com/tsoding/nob.h
 */

#if defined(_MSC_VER)
#error "MSVC ABI is not supported (cl, clang-cl). Use MSYS2 UCRT64 clang or gcc"
#elif defined(__clang__)
#if __clang_major__ < 19
#error "Clang 19+ is required. Upgrade it or try: clang-19 -o build build.c"
#endif
#elif defined(__GNUC__)
#if __GNUC__ < 15
#error "GCC 15+ is required. Upgrade it or try: gcc-15 -o build build.c"
#endif
#else
#error "Unknown compiler. Use Clang 19+ or GCC 15+"
#endif

#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define LINUX 1
#define WINDOWS 0
#include <errno.h>
#elif defined(_WIN32)
#define LINUX 0
#define WINDOWS 1
#else
#error "Only Linux and Windows (MinGW-w64 UCRT) are supported"
#endif

#if WINDOWS && __has_include("/proc/version")
#error "Use 'cc -o build build.c && ./build --cross' instead"
#endif

#include <stdio.h>

#if LINUX
#if !defined(__GLIBC__)
#error "glibc 2.38+ is required (musl and other libcs are not supported)"
#elif !__GLIBC_PREREQ(2, 38)
#error "glibc 2.38+ is required, upgrade your distribution (see: ldd --version)"
#endif
#endif

#if WINDOWS
#ifndef __MINGW64__
#error "64-bit MinGW-w64 is required, use the MSYS2 UCRT64 shell"
#endif
#ifndef _UCRT
#error "UCRT is required (not MSVCRT). MSYS2: use UCRT64. Linux: use ucrt mingw"
#endif
#endif

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define ARGS_IMPLEMENTATION
#include "src/third_party/clix/args.h"
#define PRINT_IMPLEMENTATION
#include "src/third_party/clix/print.h"
#define PROGRESS_PRINT_H
#define PROGRESS_IMPLEMENTATION
#include "src/third_party/clix/progress.h"

#if WINDOWS
#include <direct.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#define TARGET_HOST "windows"
#define NULL_DEVICE "NUL"
#define getcwd _getcwd
#define isatty _isatty
#define make_dir(path) _mkdir(path)
#define path_ncmp _strnicmp
#else
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#define TARGET_HOST "linux"
#define NULL_DEVICE "/dev/null"
#define make_dir(path) mkdir(path, 0755)
#define path_ncmp strncmp
extern char **environ;
#endif

#define STR_(x) #x
#define STR(x) STR_(x)
#ifdef __clang__
#define HOST_CLANG true
#define HOST_CC "clang"
#define HOST_CC_VERSIONED "clang-" STR(__clang_major__)
#else
#define HOST_CLANG false
#define HOST_CC "gcc"
#define HOST_CC_VERSIONED "gcc-" STR(__GNUC__)
#endif

#define CROSS_TARGET "--target=x86_64-w64-mingw32"
#define CROSS_GCC "x86_64-w64-mingw32-gcc"

#define COUNT(a) (sizeof(a) / sizeof(*(a)))
#define PATH_LEN 1024
#define CMD_LEN 64

#define KERNELS_SRC "src/bio/kernels.cu"
#define KERNELS_OUT "src/generated/kernels.fatbin"
#define KERNELS_HASH KERNELS_OUT ".hash"
#define OUTPUT_NAME "seqalign"

static const char *const flags_release[] = { "-O3", "-DNDEBUG" };
static const char *const flags_debug[] = { "-O1", "-g" };
static const char *const flags_shared[] = {
	"-Isrc", "-Isrc/third_party/clix", "-std=gnu23", "-Wall", "-Wextra",
};

static const char *const flags_kernels[] = {
	"-Isrc", "-std=c++20", "-fatbin", "-arch=all", "--threads", "0",
};

static const char *const sources[] = {
	"src/bio/align.c",	 "src/bio/cuda.c",	 "src/bio/filter.c",
	"src/bio/matrices.c",	 "src/bio/method.c",	 "src/bio/methods.c",
	"src/io/input.c",	 "src/io/output.c",	 "src/io/reader/dsv.c",
	"src/io/reader/fasta.c", "src/io/writer/hdf5.c", "src/main.c",
	"src/system/os.c",	 "src/util/args.c",	 "src/util/benchmark.c",
	"src/util/print.c",	 "src/util/progress.c",
};

static const char *const self_deps[] = {
	"build.c",
	"src/third_party/clix/args.h",
	"src/third_party/clix/print.h",
	"src/third_party/clix/progress.h",
};

static const char *const arch_all_x86_64[] = {
	"x86-64",
	"x86-64-v2",
	"x86-64-v3",
	"x86-64-v4",
};

static bool opt_debug;
static bool opt_force;
static bool opt_cross;
static bool opt_all_x86_64;
static const char *opt_arch = "native";
static const char *opt_dir = "out";
static const char *opt_cc;
static const char *opt_run;
static char built_bin[PATH_LEN];

static struct arg_callback parse_arch(const char *str, void *dest)
{
	if (!*str || strpbrk(str, "/\\ \"'"))
		return ARG_INVALID("Expected a -march value, e.g. x86-64-v3");
	*(const char **)dest = str;
	return ARG_VALID();
}

static struct arg_callback parse_dir(const char *str, void *dest)
{
	if (!*str || strlen(str) > PATH_LEN / 2)
		return ARG_INVALID("Path is empty or too long");
	*(const char **)dest = str;
	return ARG_VALID();
}

static struct arg_callback parse_cc(const char *str, void *dest)
{
	if (!str[strspn(str, " \t")] || strlen(str) >= PATH_LEN)
		return ARG_INVALID("CC is empty or too long");
	*(const char **)dest = str;
	return ARG_VALID();
}

static struct arg_callback parse_run(const char *str, void *dest)
{
	if (strlen(str) >= PATH_LEN)
		return ARG_INVALID("Arguments are too long");
	*(const char **)dest = str;
	return ARG_VALID();
}

static struct arg_callback parse_help(const char *str, void *dest)
{
	(void)str, (void)dest;
	args_help_print("Usage: ", argr.v[0], " [OPTIONS]\n", "\nRequired:\n",
			"\nOptions:\n");
	exit(EXIT_SUCCESS);
}

ARGUMENT(arg_help) = {
	.parse_callback = parse_help,
	.help = "Display this help message",
	.lopt = "help",
	.opt = 'h',
};

ARGUMENT(arg_force) = {
	.set = &opt_force,
	.help = "Rebuild C objects",
	.lopt = "force",
	.opt = 'f',
};

ARGUMENT(arg_debug) = {
	.set = &opt_debug,
	.help = "Debug build",
	.lopt = "debug",
};

ARGS_DECLARE(arg_arch, arg_run);
ARGUMENT(arg_all_x86_64) = {
	.set = &opt_all_x86_64,
	.help = "Build x86-64, x86-64-v2, x86-64-v3 and x86-64-v4",
	.lopt = "all-x86-64",
	.cons_phase = ARG_RELATION_VALIDATE_SET,
	ARG_CONFLICTS(&arg_arch, &arg_run),
};

ARGUMENT(arg_arch) = {
	.param_req = ARG_PARAM_REQUIRED,
	.param = "LEVEL",
	.dest = &opt_arch,
	.parse_callback = parse_arch,
	.help = "Value for -march (default: native)",
	.lopt = "arch",
};

ARGUMENT(arg_dir) = {
	.param_req = ARG_PARAM_REQUIRED,
	.param = "DIR",
	.dest = &opt_dir,
	.parse_callback = parse_dir,
	.help = "Build directory (default: out)",
	.lopt = "dir",
	.opt = 'B',
};

#if LINUX
ARGS_DECLARE(arg_cross);

ARGUMENT(arg_cross) = {
	.set = &opt_cross,
	.help = "Cross compile for Windows (MinGW-w64)",
	.lopt = "cross",
};
#endif

ARGUMENT(arg_cc) = {
	.param_req = ARG_PARAM_REQUIRED,
	.param = "'CC'",
	.dest = &opt_cc,
	.parse_callback = parse_cc,
	.help = "Quoted compiler + flags command (default: '" HOST_CC "')",
	.lopt = "cc",
};

ARGUMENT(arg_run) = {
	.param_req = ARG_PARAM_REQUIRED,
	.param = "'ARGS'",
	.dest = &opt_run,
	.parse_callback = parse_run,
	.help = "Run " OUTPUT_NAME " with quoted args e.g. --run '-i in.csv'",
	.lopt = "run",
};

#define path_fmt(buf, ...)                                                          \
	do {                                                                        \
		if (snprintf(buf, sizeof(buf), __VA_ARGS__) >=                      \
		    (int)sizeof(buf)) {                                             \
			perr("Path too long, use a shorter project path or --dir"); \
			exit(EXIT_FAILURE);                                         \
		}                                                                   \
	} while (0)

static bool file_exists(const char *path)
{
	struct stat st;
	return stat(path, &st) == 0 && !S_ISDIR(st.st_mode);
}

static time_t file_mtime(const char *path)
{
	struct stat st;
	return stat(path, &st) == 0 ? st.st_mtime : 0;
}

static char *file_read(const char *path, size_t *len)
{
	FILE *f = fopen(path, "rb");
	if (!f)
		return NULL;

	size_t n = 0, cap = 1 << 16;
	char *buf = malloc(cap);
	while (buf) {
		n += fread(buf + n, 1, cap - n - 1, f);
		if (n < cap - 1)
			break;
		char *bigger = realloc(buf, cap *= 2);
		if (!bigger)
			free(buf);
		buf = bigger;
	}

	if (buf && ferror(f)) {
		free(buf);
		buf = NULL;
	}
	fclose(f);

	if (buf) {
		buf[n] = '\0';
		if (len)
			*len = n;
	}
	return buf;
}

static bool dir_create(const char *path)
{
	char buf[PATH_LEN];
	path_fmt(buf, "%s", path);

	for (char *s = buf + 1; *s; s++) {
		if (*s != '/' && *s != '\\')
			continue;
		char saved = *s;
		*s = '\0';
		make_dir(buf);
		*s = saved;
	}

	struct stat st;
	make_dir(buf);
	return stat(buf, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool file_move(const char *from, const char *to)
{
#if WINDOWS
	return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING);
#else
	return rename(from, to) == 0;
#endif
}

#define HASH_INIT UINT64_C(0xcbf29ce484222325)

static uint64_t hash_bytes(uint64_t h, const void *data, size_t n)
{
	const unsigned char *d = data;
	for (size_t i = 0; i < n; i++)
		h = (h ^ d[i]) * UINT64_C(0x100000001b3);
	return h;
}

static uint64_t hash_str(uint64_t h, const char *s)
{
	return hash_bytes(h, s, strlen(s) + 1);
}

static bool hash_file(uint64_t *h, const char *path, bool text)
{
	size_t n = 0;
	char *data = file_read(path, &n);
	if (!data)
		return false;

	if (text) {
		size_t w = 0;
		for (size_t r = 0; r < n; r++) {
			if (data[r] != '\r')
				data[w++] = data[r];
		}
		n = w;
	}

	*h = hash_bytes(*h, data, n);
	free(data);
	return true;
}

static bool hash_matches(const char *path, uint64_t h)
{
	char *text = file_read(path, NULL);
	if (!text)
		return false;

	bool same = strtoull(text, NULL, 16) == h;
	free(text);
	return same;
}

static void hash_store(const char *path, uint64_t h)
{
	FILE *f = fopen(path, "wb");
	if (!f)
		return;
	fprintf(f, "%016" PRIx64 "\n", h);
	fclose(f);
}

static bool dep_for_each(const char *depf,
			 bool (*fn)(const char *dep, void *ctx), void *ctx)
{
	char *text = file_read(depf, NULL);
	if (!text)
		return false;

	char *s = strchr(text, ':');
	bool ok = s != NULL;
	if (s)
		s++;

	while (ok && *s) {
		char dep[PATH_LEN];
		size_t n = 0;

		while (*s && strchr(" \t\r\n", *s))
			s++;

		while (*s && !strchr(" \t\r\n", *s)) {
			if (*s == '\\' && (s[1] == '\n' || s[1] == '\r')) {
				s++;
				break;
			}
			if ((*s == '\\' && (s[1] == ' ' || s[1] == '#')) ||
			    (*s == '$' && s[1] == '$'))
				s++;
			if (n < sizeof(dep) - 1)
				dep[n++] = *s;
			s++;
		}

		if (n) {
			dep[n] = '\0';
			ok = fn(dep, ctx);
		}
	}

	free(text);
	return ok;
}

static bool dep_hash(const char *dep, void *ctx)
{
	uint64_t *h = ctx;
	*h = hash_str(*h, dep);
	return hash_file(h, dep, false);
}

static bool dep_older(const char *dep, void *ctx)
{
	return file_mtime(dep) <= *(const time_t *)ctx;
}

struct cmd {
	const char *v[CMD_LEN];
	size_t n;
};

#define cmd_add(c, ...) \
	cmd_add_list(c, (const char *const[]){ __VA_ARGS__, NULL })
#define cmd_add_array(c, a)                              \
	do {                                             \
		for (size_t i_ = 0; i_ < COUNT(a); i_++) \
			cmd_add(c, (a)[i_]);             \
	} while (0)

static void cmd_add_list(struct cmd *c, const char *const *args)
{
	for (; *args; args++) {
		if (c->n >= CMD_LEN - 1) {
			perr("CMD_LEN exceeded, increase it");
			exit(EXIT_FAILURE);
		}
		c->v[c->n++] = *args;
	}
	c->v[c->n] = NULL;
}

#if WINDOWS
static bool win_cmdline(char *out, size_t size, const char *const *argv)
{
	size_t n = 0;
#define put(c)                        \
	do {                          \
		if (n + 1 >= size)    \
			return false; \
		out[n++] = (c);       \
	} while (0)
	for (size_t i = 0; argv[i]; i++) {
		if (i)
			put(' ');
		put('"');
		size_t slashes = 0;
		for (const char *s = argv[i]; *s; s++) {
			if (*s == '"') {
				for (size_t k = 0; k <= slashes; k++)
					put('\\');
			}
			slashes = *s == '\\' ? slashes + 1 : 0;
			put(*s);
		}
		while (slashes--)
			put('\\');
		put('"');
	}
#undef put
	out[n] = '\0';
	return true;
}
#endif

static int run(const char *const *argv, const char *output)
{
	fflush(stdout);
#if WINDOWS
	char line[32768];
	if (!win_cmdline(line, sizeof(line), argv))
		return -1;

	STARTUPINFOA si = { .cb = sizeof(si) };
	PROCESS_INFORMATION pi = { 0 };
	HANDLE file = INVALID_HANDLE_VALUE;
	if (output) {
		SECURITY_ATTRIBUTES sa = { sizeof(sa), NULL, TRUE };
		file = CreateFileA(output, GENERIC_WRITE, FILE_SHARE_WRITE, &sa,
				   CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
		if (file == INVALID_HANDLE_VALUE)
			return -1;
		si.dwFlags = STARTF_USESTDHANDLES;
		si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
		si.hStdOutput = file;
		si.hStdError = file;
	}

	BOOL started = CreateProcessA(NULL, line, NULL, NULL, TRUE, 0, NULL,
				      NULL, &si, &pi);
	if (file != INVALID_HANDLE_VALUE)
		CloseHandle(file);
	if (!started)
		return -1;

	DWORD code = 1;
	WaitForSingleObject(pi.hProcess, INFINITE);
	GetExitCodeProcess(pi.hProcess, &code);
	CloseHandle(pi.hProcess);
	CloseHandle(pi.hThread);
	return (int)code;
#else
	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init(&fa);
	if (output) {
		posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, output,
						 O_WRONLY | O_CREAT | O_TRUNC,
						 0644);
		posix_spawn_file_actions_adddup2(&fa, STDOUT_FILENO,
						 STDERR_FILENO);
	}

	pid_t pid;
	int err = posix_spawnp(&pid, argv[0], &fa, NULL, (char *const *)argv,
			       environ);
	posix_spawn_file_actions_destroy(&fa);
	if (err)
		return -1;

	int status;
	while (waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -1;
	}
	return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
#endif
}

static void log_print(const char *path)
{
	size_t n = 0;
	char *text = file_read(path, &n);
	if (text && n) /* TODO: Change to perr once multiline is supported */
		fwrite(text, 1, n, stderr);
	free(text);
}

static int thread_count(void)
{
#if WINDOWS
	int n = 0;
	DWORD_PTR proc, sys;
	if (GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys))
		n = __builtin_popcountll((unsigned long long)proc);
	if (n < 1) {
		SYSTEM_INFO si;
		GetSystemInfo(&si);
		n = (int)si.dwNumberOfProcessors;
	}
#else
	long n = 0;
	cpu_set_t set;
	if (sched_getaffinity(0, sizeof(set), &set) == 0)
		n = CPU_COUNT(&set);
	if (n < 1)
		n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
	return n < 1 ? 1 : (int)n;
}

static const char *host_cc(void)
{
	const char *const probe[] = { HOST_CC_VERSIONED, "--version", NULL };
	return run(probe, NULL_DEVICE) == 0 ? HOST_CC_VERSIONED : HOST_CC;
}

static void self_cmd(struct cmd *c, const char *output)
{
	static const char *cc;
	if (!cc)
		cc = host_cc();

	*c = (struct cmd){ 0 };
	cmd_add(c, cc);
	if (!HOST_CLANG)
		cmd_add(c, "-std=gnu23");
	cmd_add(c, "-o", output, "build.c");
}

static void rebuild_self(char **argv)
{
	char self[PATH_LEN] = { 0 };
	char temp[PATH_LEN];
#if WINDOWS
	DWORD len = GetModuleFileNameA(NULL, self, sizeof(self) - 1);
	if (!len || len >= sizeof(self) - 1)
		return;
	path_fmt(temp, "%s.old", self);
	DeleteFileA(temp);
#else
	if (readlink("/proc/self/exe", self, sizeof(self) - 1) < 0)
		return;
	path_fmt(temp, "%s.new", self);
#endif
	if (getenv("BUILD_REBUILT"))
		return;

	time_t built = file_mtime(self);
	bool stale = false;
	for (size_t i = 0; i < COUNT(self_deps); i++)
		stale |= file_mtime(self_deps[i]) > built;
	if (!stale)
		return;

	pinfo("Rebuilding build.c");
	psection_end();

	struct cmd c;

#if WINDOWS
	if (!file_move(self, temp)) {
		perr("Could not rename the old build binary");
		exit(EXIT_FAILURE);
	}
	self_cmd(&c, self);
	if (run(c.v, NULL) != 0) {
		file_move(temp, self);
		perr("Failed to rebuild build.c, see the errors above");
		exit(EXIT_FAILURE);
	}
	_putenv("BUILD_REBUILT=1");
	argv[0] = self;
	int code = run((const char *const *)argv, NULL);
	exit(code < 0 ? EXIT_FAILURE : code);
#else
	self_cmd(&c, temp);
	if (run(c.v, NULL) != 0 || !file_move(temp, self)) {
		perr("Failed to rebuild build.c, see the errors above");
		exit(EXIT_FAILURE);
	}
	setenv("BUILD_REBUILT", "1", 1);
	execv(self, argv);
	perr("Could not restart build, run it again");
	exit(EXIT_FAILURE);
#endif
}

static struct {
	const char *target;
	struct cmd cc;
	bool clang;
	bool lld;
	bool lto;
	uint64_t seed;
	uint64_t arch_seed;
} tc;

struct candidate {
	const char *cc;
	const char *target;
};

static void toolchain_set(struct candidate candidate)
{
	static char buf[PATH_LEN];
	path_fmt(buf, "%s", candidate.cc);
	tc.cc = (struct cmd){ 0 };
	if (file_exists(buf)) {
		cmd_add(&tc.cc, buf);
	} else {
		for (char *t = strtok(buf, " \t"); t; t = strtok(NULL, " \t"))
			cmd_add(&tc.cc, t);
	}
	if (*candidate.target)
		cmd_add(&tc.cc, candidate.target);
}

static bool toolchain_check(const char *src, const char *exe, const char *log)
{
	struct cmd c = tc.cc;
	cmd_add(&c, "-std=gnu23", src, "-o", exe);
	if (run(c.v, log) == 0)
		return true;

	cmd_add(&c, "-fuse-ld=lld");
	return run(c.v, NULL_DEVICE) == 0;
}

static size_t toolchain_candidates(struct candidate *list)
{
	size_t n = 0;
	if (opt_cc) {
		list[n++] = (struct candidate){ opt_cc, "" };
		if (opt_cross)
			list[n++] = (struct candidate){ opt_cc, CROSS_TARGET };
	} else if (!opt_cross) {
		list[n++] = (struct candidate){ HOST_CC_VERSIONED, "" };
		list[n++] = (struct candidate){ HOST_CC, "" };
	} else {
		if (!HOST_CLANG)
			list[n++] = (struct candidate){ CROSS_GCC, "" };
		else
			list[n++] = (struct candidate){ HOST_CC_VERSIONED,
							CROSS_TARGET };
		list[n++] = (struct candidate){ "clang", CROSS_TARGET };
		if (HOST_CLANG)
			list[n++] = (struct candidate){ CROSS_GCC, "" };
	}
	return n;
}

static bool probe_source(const char *path)
{
	FILE *f = fopen(path, "wb");
	if (!f)
		return false;

	fprintf(f,
		"#include <stdio.h>\n"
		"#if defined(__clang__)\n"
		"#if __clang_major__ < 19\n"
		"#error Clang 19+ is required\n"
		"#endif\n"
		"#elif !defined(__GNUC__) || __GNUC__ < 15\n"
		"#error GCC 15+ or Clang 19+ is required\n"
		"#endif\n"
		"#if %sdefined(_WIN32)\n"
		"#error Compiler targets the wrong OS\n"
		"#endif\n"
		"#if defined(_WIN32) && (!defined(__MINGW64__) || !defined(_UCRT))\n"
		"#error 64-bit UCRT MinGW-w64 is required\n"
		"#endif\n"
		"int main(void) { return 0; }\n",
		strcmp(tc.target, "windows") == 0 ? "!" : "");
	return fclose(f) == 0;
}

static bool probe_linker(const char *src, const char *exe, bool lld)
{
	struct cmd c = tc.cc;
	if (lld)
		cmd_add(&c, "-fuse-ld=lld");
	cmd_add(&c, "-flto=thin", src, "-o", exe);
	return run(c.v, NULL_DEVICE) == 0;
}

static bool probe_toolchain(void)
{
	tc.target = opt_cross ? "windows" : TARGET_HOST;

	char src[PATH_LEN], exe[PATH_LEN], log[PATH_LEN];
	path_fmt(src, "%s/probe.c", opt_dir);
	path_fmt(exe, "%s/probe.exe", opt_dir);
	if (!probe_source(src)) {
		perr("Cannot write to the build directory");
		return false;
	}

	struct candidate list[3];
	size_t n = toolchain_candidates(list), i = 0;
	for (; i < n; i++) {
		toolchain_set(list[i]);
		path_fmt(log, "%s/toolchain%zu.log", opt_dir, i);
		remove(log);
		if (toolchain_check(src, exe, log))
			break;
	}

	if (i == n) {
		for (i = 0; i < n; i++) {
			perr("Error using %s %s", list[i].cc, list[i].target);
			path_fmt(log, "%s/toolchain%zu.log", opt_dir, i);
			struct stat st;
			if (stat(log, &st) == 0 && st.st_size)
				log_print(log);
		}
		perr("No working compiler for %s", tc.target);
		pinfol("See above, or pick one with --cc");
		return false;
	}

	struct cmd version = tc.cc;
	cmd_add(&version, "--version");
	path_fmt(log, "%s/toolchain.log", opt_dir);
	char *text = NULL;
	tc.seed = HASH_INIT;
	if (run(version.v, log) != 0 || !hash_file(&tc.seed, log, false) ||
	    !(text = file_read(log, NULL))) {
		perr("Could not get the compiler version");
		return false;
	}
	tc.clang = strstr(text, "clang") != NULL;
	free(text);

	tc.lto = true;
	if (tc.clang) {
		tc.lld = probe_linker(src, exe, true);
		if (!tc.lld) {
			tc.lto = probe_linker(src, exe, false);
			pwarn("lld not found, using the default linker");
			if (!tc.lto)
				pwarnm("Default linker can't do ThinLTO, LTO is off");
			pwarnl("Install lld for faster ThinLTO links");
		}
	}
	remove(src);
	remove(exe);
	return true;
}

static bool probe_march(const char *march)
{
	char log[PATH_LEN];
	path_fmt(log, "%s/march.log", opt_dir);

	struct cmd c = tc.cc;
	cmd_add(&c, march, "-dM", "-E", "-x", "c", NULL_DEVICE);
	tc.arch_seed = tc.seed;
	if (run(c.v, log) == 0 && hash_file(&tc.arch_seed, log, false))
		return true;

	log_print(log);
	perr("Compiler does not accept %s", march);
	return false;
}

static bool probe_nvcc(char *out, size_t size)
{
	const char *exe = WINDOWS ? "nvcc.exe" : "nvcc";
	const char *vars[] = { "CUDA_PATH", "CUDA_HOME" };
	for (size_t i = 0; i < COUNT(vars); i++) {
		const char *root = getenv(vars[i]);
		if (!root)
			continue;
		snprintf(out, size, "%s/bin/%s", root, exe);
		if (file_exists(out))
			return true;
	}

	snprintf(out, size, "%s", exe);
	const char *const probe[] = { out, "--version", NULL };
	return run(probe, NULL_DEVICE) == 0;
}

static uint64_t kernels_seed(void)
{
	uint64_t h = HASH_INIT;
	for (size_t i = 0; i < COUNT(flags_kernels); i++)
		h = hash_str(h, flags_kernels[i]);
	return h;
}

static bool kernels_stale(void)
{
	if (!file_exists(KERNELS_OUT))
		return true;

	char *text = file_read(KERNELS_HASH, NULL);
	if (!text)
		return true;

	bool ok = true;
	size_t lines = 0;
	for (char *line = strtok(text, "\r\n"); ok && line;
	     line = strtok(NULL, "\r\n"), lines++) {
		char *path = strchr(line, ' ');
		uint64_t h = kernels_seed();
		ok = path && hash_file(&h, path + 1, true) &&
		     strtoull(line, NULL, 16) == h;
	}

	free(text);
	return !ok || !lines;
}

struct manifest {
	FILE *file;
	char root[PATH_LEN];
	time_t started;
	bool changed;
};

static bool manifest(const char *dep, void *ctx)
{
	struct manifest *m = ctx;
	char path[PATH_LEN];
	path_fmt(path, "%s", dep);
	for (char *s = path; *s; s++) {
		if (*s == '\\')
			*s = '/';
	}

	const char *rel = path;
	size_t root_len = strlen(m->root);
	if (path_ncmp(path, m->root, root_len) == 0 && path[root_len] == '/')
		rel = path + root_len + 1;

	bool absolute = rel[0] == '/' || (rel[0] && rel[1] == ':');
	if (absolute || strncmp(rel, "../", 3) == 0)
		return true;

	m->changed |= file_mtime(rel) > m->started;
	uint64_t h = kernels_seed();
	if (hash_file(&h, rel, true))
		fprintf(m->file, "%016" PRIx64 " %s\n", h, rel);
	return true;
}

static bool kernels_build(const char *root)
{
	if (!kernels_stale())
		return true;

	char nvcc[PATH_LEN];
	if (!probe_nvcc(nvcc, sizeof(nvcc))) {
		if (!file_exists(KERNELS_OUT)) {
			perr("nvcc not found and no cached kernels exist");
			pinfol("Install CUDA or set CUDA_PATH");
			return false;
		}
		pwarn("nvcc not found, using cached kernels");
		pwarnl("They may not match the current sources");
		return true;
	}

	const char *temp = "src/generated/kernels.tmp.fatbin";
	char depf[PATH_LEN];
	path_fmt(depf, "%s/kernels.d", opt_dir);
	if (!dir_create("src/generated")) {
		perr("Cannot create src/generated");
		return false;
	}

	pinfo("Compiling CUDA kernels... (this takes a while)");
	struct cmd c = { 0 };
	cmd_add(&c, nvcc);
	cmd_add_array(&c, flags_kernels);
	cmd_add(&c, KERNELS_SRC, "-o", temp, "-MD", "-MF", depf, "-MT", "x");

	remove(KERNELS_HASH);
	time_t started = time(NULL);
	if (run(c.v, NULL) != 0 || !file_move(temp, KERNELS_OUT)) {
		remove(temp);
		perr("nvcc failed, see the errors above");
		pinfol("Check that your host compiler suits CUDA");
		return false;
	}

	struct manifest m = {
		.file = fopen(KERNELS_HASH, "wb"),
		.started = started,
	};
	path_fmt(m.root, "%s", root);
	if (!m.file) {
		pwarn("Could not write the kernel hash file");
		return true;
	}
	bool ok = dep_for_each(depf, manifest, &m);
	fclose(m.file);
	if (!ok) {
		remove(KERNELS_HASH);
		pwarn("Could not read nvcc dependency file");
	} else if (m.changed) {
		remove(KERNELS_HASH);
		pwarn("Kernel sources changed while compiling");
		pwarnl("They will be recompiled on the next build");
	}
	return true;
}

struct unit {
	const char *src;
	char obj[PATH_LEN];
	char dep[PATH_LEN + 8];
	char hash[PATH_LEN + 8];
	char log[PATH_LEN + 8];
	bool compiled;
	bool failed;
};

static struct unit units[COUNT(sources)];
static struct cmd compile_cmd;
static size_t next_unit;
static bool color;

static void unit_cmd(const struct unit *u, struct cmd *c)
{
	*c = compile_cmd;
	cmd_add(c, "-c", u->src, "-o", u->obj);
}

static bool unit_hash(const struct unit *u, const struct cmd *c, uint64_t *h)
{
	*h = tc.arch_seed;
	for (size_t i = 0; i < c->n; i++)
		*h = hash_str(*h, c->v[i]);
	return dep_for_each(u->dep, dep_hash, h);
}

static void unit_build(struct unit *u)
{
	struct cmd c;
	unit_cmd(u, &c);

	uint64_t h;
	if (!opt_force && file_exists(u->obj) && unit_hash(u, &c, &h) &&
	    hash_matches(u->hash, h))
		return;

	remove(u->hash);
	cmd_add(&c, "-MD", "-MF", u->dep, "-MT", "x");
	if (color)
		cmd_add(&c, "-fdiagnostics-color=always");

	u->compiled = true;
	time_t started = time(NULL);
	u->failed = run(c.v, u->log) != 0;
	if (u->failed)
		return;

	unit_cmd(u, &c);
	if (dep_for_each(u->dep, dep_older, &started) && unit_hash(u, &c, &h))
		hash_store(u->hash, h);
}

#if WINDOWS
static unsigned __stdcall worker(void *arg)
#else
static void *worker(void *arg)
#endif
{
	(void)arg;
	for (;;) {
		size_t i = __atomic_fetch_add(&next_unit, 1, __ATOMIC_RELAXED);
		if (i >= COUNT(sources))
			break;
		unit_build(&units[i]);
		progress_add(1);
	}
	return 0;
}

static void compile_all(void)
{
#if WINDOWS
	HANDLE threads[COUNT(sources)];
#else
	pthread_t threads[COUNT(sources)];
#endif
	size_t n = (size_t)thread_count();
	if (n > COUNT(sources))
		n = COUNT(sources);

	next_unit = 0;
	progress_start(COUNT(sources), (int)n, 16, "Compiling");

	size_t started = 0;
	for (; started < n; started++) {
#if WINDOWS
		uintptr_t h = _beginthreadex(NULL, 0, worker, NULL, 0, NULL);
		if (!h)
			break;
		threads[started] = (HANDLE)h;
#else
		if (pthread_create(&threads[started], NULL, worker, NULL))
			break;
#endif
	}

	if (!started)
		worker(NULL);

	for (size_t i = 0; i < started; i++) {
#if WINDOWS
		WaitForSingleObject(threads[i], INFINITE);
		CloseHandle(threads[i]);
#else
		pthread_join(threads[i], NULL);
#endif
	}

	progress_end(true);
}

static void json_string(FILE *f, const char *s)
{
	fputc('"', f);
	for (; *s; s++) {
		if (*s == '"' || *s == '\\')
			fputc('\\', f);
		fputc(*s, f);
	}
	fputc('"', f);
}

static void json_entry(FILE *f, const char *root, const char *file,
		       const struct cmd *c)
{
	fputs("{\n  \"directory\": ", f);
	json_string(f, root);
	fputs(",\n  \"file\": ", f);
	json_string(f, file);
	fputs(",\n  \"arguments\": [", f);
	for (size_t a = 0; a < c->n; a++) {
		if (a)
			fputs(", ", f);
		json_string(f, c->v[a]);
	}
	fputs("]\n}", f);
}

static void json_compile_commands(const char *root)
{
	FILE *f = fopen("compile_commands.json", "wb");
	if (!f) {
		pwarn("Could not write compile_commands.json");
		return;
	}

	struct cmd c;
	self_cmd(&c, WINDOWS ? "build.exe" : "build");
#if WINDOWS
	cmd_add(&c, CROSS_TARGET);
#endif
	fputs("[\n", f);
	json_entry(f, root, "build.c", &c);
	for (size_t i = 0; i < COUNT(sources); i++) {
		unit_cmd(&units[i], &c);
		fputs(",\n", f);
		json_entry(f, root, units[i].src, &c);
	}
	fputs("\n]\n", f);
	fclose(f);
}

static bool link_all(const char *dir)
{
	char out[PATH_LEN], hash[PATH_LEN], cache[PATH_LEN];
	bool windows = strcmp(tc.target, "windows") == 0;
	path_fmt(out, "%s/%s%s", dir, OUTPUT_NAME, windows ? ".exe" : "");
	path_fmt(hash, "%s/link.hash", dir);
	path_fmt(cache, "-Wl,--thinlto-cache-dir=%s/thinlto-cache", dir);

	struct cmd c = compile_cmd;
	if (tc.clang && tc.lld) {
		cmd_add(&c, "-fuse-ld=lld");
		if (tc.lto)
			cmd_add(&c, cache);
	}
	for (size_t i = 0; i < COUNT(sources); i++)
		cmd_add(&c, units[i].obj);
	cmd_add(&c, "-o", out);

	uint64_t h = tc.arch_seed;
	bool hashed = true;
	for (size_t i = 0; i < c.n; i++)
		h = hash_str(h, c.v[i]);
	for (size_t i = 0; i < COUNT(sources); i++)
		hashed &= hash_file(&h, units[i].obj, false);

	path_fmt(built_bin, "%s", out);

	if (!opt_force && hashed && file_exists(out) && hash_matches(hash, h)) {
		pinfo("Already up to date");
		return true;
	}

	remove(hash);
	pinfo("Linking %s ...", OUTPUT_NAME);
	if (run(c.v, NULL) != 0) {
		perr("Linking failed, see the errors above");
		pinfol("If LTO objects are stale, try --force");
		return false;
	}
	if (hashed)
		hash_store(hash, h);
	pinfo("Built %s", out);
	return true;
}

static bool build_arch(const char *arch, const char *root)
{
	const char *mode = opt_debug ? "debug" : "release";
	char dir[PATH_LEN], obj_dir[PATH_LEN], march[256];
	path_fmt(dir, "%s/%s-%s-%s", opt_dir, mode, tc.target, arch);
	path_fmt(obj_dir, "%s/obj", dir);
	path_fmt(march, "-march=%s", arch);

	psection("Compiling %s-%s-%s", mode, tc.target, arch);
	if (!dir_create(obj_dir)) {
		perr("Cannot create the build directory");
		pinfol("Check permissions or use --dir");
		return false;
	}

	if (!probe_march(march))
		return false;

	static char define[PATH_LEN + 64];
	path_fmt(define, "-DCUDA_KERNELS=\"%s/%s\"", root, KERNELS_OUT);

	compile_cmd = tc.cc;
	cmd_add(&compile_cmd, define);
	cmd_add_array(&compile_cmd, flags_shared);
	if (tc.clang)
		cmd_add(&compile_cmd, "-Wno-ignored-attributes");
	if (opt_debug)
		cmd_add_array(&compile_cmd, flags_debug);
	else
		cmd_add_array(&compile_cmd, flags_release);
	cmd_add(&compile_cmd, march);
	if (tc.lto)
		cmd_add(&compile_cmd, tc.clang ? "-flto=thin" : "-flto=auto");

	memset(units, 0, sizeof(units));
	for (size_t i = 0; i < COUNT(sources); i++) {
		struct unit *u = &units[i];
		u->src = sources[i];
		path_fmt(u->obj, "%s/%s.o", obj_dir, u->src);
		for (char *s = u->obj + strlen(obj_dir) + 1; *s; s++) {
			if (*s == '/')
				*s = '_';
		}
		path_fmt(u->dep, "%s.d", u->obj);
		path_fmt(u->hash, "%s.hash", u->obj);
		path_fmt(u->log, "%s.log", u->obj);
	}

	json_compile_commands(root);
	compile_all();

	size_t compiled = 0, failed = 0;
	for (size_t i = 0; i < COUNT(sources); i++) {
		if (units[i].compiled) {
			compiled++;
			log_print(units[i].log);
		}
		failed += units[i].failed;
	}

	if (failed) {
		perr("%zu of %zu files failed to compile", failed,
		     (size_t)COUNT(sources));
		for (size_t i = 0; i < COUNT(sources); i++) {
			if (units[i].failed)
				perrm("%s", units[i].src);
		}
		pinfol("Fix the errors above and run again");
		return false;
	}

	pinfo("Compiled %zu of %zu files", compiled, COUNT(sources));
	size_t skipped = COUNT(sources) - compiled;
	if (skipped)
		pinfol("Skipped %zu unchanged files", skipped);
	return link_all(dir);
}

#if LINUX
static void wine_path(void)
{
	if (getenv("WINEPATH"))
		return;

	const char *const dirs[] = {
		/*  Arch  */ "/usr/x86_64-w64-mingw32/bin",
		/* Fedora */ "/usr/x86_64-w64-mingw32/sys-root/mingw/bin",
		/* Debian */ "/usr/x86_64-w64-mingw32/lib",
	};

	char dir[PATH_LEN], dll[PATH_LEN + 32];
	const char *prefix = getenv("MINGW_PREFIX");
	for (size_t i = 0; i <= COUNT(dirs); i++) {
		if (i)
			path_fmt(dir, "%s", dirs[i - 1]);
		else if (prefix)
			path_fmt(dir, "%s/bin", prefix);
		else
			continue;

		path_fmt(dll, "%s/libwinpthread-1.dll", dir);
		if (file_exists(dll)) {
			setenv("WINEPATH", dir, 1);
			setenv("WINEDEBUG", "-all", 1);
			setenv("EGL_LOG_LEVEL", "fatal", 1);
			setenv("MESA_LOG_LEVEL", "fatal", 1);
			pinfo("WINEPATH=%s", dir);
			return;
		}
	}

	pwarn("MinGW DLLs not found, set WINEPATH if needed");
}
#endif

static int run_built(void)
{
	static char buf[PATH_LEN];
	snprintf(buf, sizeof(buf), "%s", opt_run);

	struct cmd c = { 0 };
#if LINUX
	if (opt_cross) {
		cmd_add(&c, "wine");
		wine_path();
	}
#endif
	cmd_add(&c, built_bin);
	for (char *t = strtok(buf, " \t"); t; t = strtok(NULL, " \t"))
		cmd_add(&c, t);

#if LINUX
	if (opt_cross)
		cmd_add(&c, "-D");
#endif

	pinfo("Running %s", built_bin);
	psection_end();

	int code = run(c.v, NULL);
	if (code < 0) {
		perr("Could not run %s", c.v[0]);
		return EXIT_FAILURE;
	}
	return code;
}

int main(int argc, char **argv)
{
	print_nodetail = true;
	rebuild_self(argv);
#if WINDOWS
	_putenv("BUILD_REBUILT=");
#else
	unsetenv("BUILD_REBUILT");
#endif
	if (!args_parse(argc, argv) || !args_validate())
		return EXIT_FAILURE;
	args_actions();

	if (!file_exists("build.c") || !file_exists(sources[0])) {
		perr("Run this from the project root directory");
		return EXIT_FAILURE;
	}

	char root[PATH_LEN];
	if (!getcwd(root, sizeof(root))) {
		perr("Cannot get the current directory");
		return EXIT_FAILURE;
	}
	for (char *s = root; *s; s++) {
		if (*s == '\\')
			*s = '/';
	}

	color = isatty(2);
	psection("Setup");
	if (!dir_create(opt_dir)) {
		perr("Cannot create the build directory");
		pinfol("Is it a file? Check permissions or use --dir");
		return EXIT_FAILURE;
	}
	if (!probe_toolchain())
		return EXIT_FAILURE;
	pinfo("Compiler: %s", tc.cc.v[0]);
	if (!kernels_build(root))
		return EXIT_FAILURE;

	if (!opt_all_x86_64) {
		if (!build_arch(opt_arch, root))
			return EXIT_FAILURE;
		return opt_run ? run_built() : EXIT_SUCCESS;
	}

	for (size_t i = 0; i < COUNT(arch_all_x86_64); i++) {
		if (!build_arch(arch_all_x86_64[i], root))
			return EXIT_FAILURE;
	}
	return EXIT_SUCCESS;
}
