#include "util/benchmark.h"

#include <args.h>
#include <print.h>

#include "io/input.h"
#include "system/os.h"
#include "util/macros.h"

static struct {
	double total;
	double input_start;
	double input;
	double output_start;
	double output;
	double align_start;
	double align;
	double filter_start;
	double filter;
} g_times;

#define BUF_SIZE 64

static void bench_format_time(char *buf, double sec)
{
	if (sec < 1e-3) {
		snprintf(buf, BUF_SIZE, "%.3f us", sec * 1e6);
	} else if (sec < 1.0) {
		snprintf(buf, BUF_SIZE, "%.3f ms", sec * 1e3);
	} else if (sec < 60.0) {
		snprintf(buf, BUF_SIZE, "%.3f s", sec);
	} else if (sec < 3600.0) {
		unsigned min = (unsigned)(sec / 60.0);
		double rem = sec - (double)min * 60.0;
		snprintf(buf, BUF_SIZE, "%um %.3fs", min, rem);
	} else {
		unsigned h = (unsigned)(sec / 3600.0);
		unsigned min = (unsigned)(sec / 60.0) % 60;
		double rem = sec - (double)(unsigned)(sec / 60.0) * 60.0;
		snprintf(buf, BUF_SIZE, "%uh %um %.3fs", h, min, rem);
	}
}

static void bench_format_magnitude(char *buf, double num)
{
	if (num < 100.0) {
		snprintf(buf, BUF_SIZE, "%.3f", num);
	} else if (num < 100000.0) {
		snprintf(buf, BUF_SIZE, "%.3f K", num / 100.0);
	} else if (num < 100000000.0) {
		snprintf(buf, BUF_SIZE, "%.3f M", num / 100000.0);
	} else if (num < 100000000000.0) {
		snprintf(buf, BUF_SIZE, "%.3f B", num / 100000000.0);
	} else if (num < 100000000000000.0) {
		snprintf(buf, BUF_SIZE, "%.3f T", num / 100000000000.0);
	} else if (num < (double)((size_t)1 << 53)) {
		snprintf(buf, BUF_SIZE, "%.3f Q", num / 100000000000000.0);
	} else {
		snprintf(buf, BUF_SIZE, "%.3e", num);
	}
}

static void bench_print_time(const char *name, double sec)
{
	char buf[BUF_SIZE];
	bench_format_time(buf, sec);
	pinfo("%s: %s", name, buf);
}

static bool mode_benchmark;
#define BENCH(type, name)                                                    \
	void bench_##type##_start(void)                                      \
	{                                                                    \
		if (mode_benchmark)                                          \
			g_times.type##_start = time_current();               \
	}                                                                    \
	void bench_##type##_end(void)                                        \
	{                                                                    \
		if (mode_benchmark) {                                        \
			double time = time_current() - g_times.type##_start; \
			g_times.type += time;                                \
			g_times.total += time;                               \
		}                                                            \
	}                                                                    \
	void bench_##type##_print(void)                                      \
	{                                                                    \
		if (mode_benchmark)                                          \
			bench_print_time(name, g_times.type);                \
	}

BENCH(input, "Input")
BENCH(filter, "Filtering")
BENCH(align, "Alignment")
BENCH(output, "Output")

static void bench_print_section(const char *name, double time)
{
	char buf[BUF_SIZE];
	bench_format_time(buf, time);
	pinfom("%s: %s (%.1f%%)", name, buf, (time / g_times.total) * 100.0);
}

void bench_total_print(const struct input *input)
{
	if (!mode_benchmark || !input)
		return;

	struct input in = *input;
	u32 in_min = in.meta[0].len;
	double sum_sq = 0.0;
	for (u32 i = 0; i < in.num; i++) {
		u32 len = in.meta[i].len;
		sum_sq += (double)len * (double)len;
		if (len < in_min)
			in_min = len;
	}

	struct meta last = in.meta[in.num - 1];
	u32 sum = last.off + last.len + 1 - in.num;
	double avg = (double)sum / (double)in.num;
	double variance = (double)sum_sq / (double)in.num - avg * avg;
	double stddev = max(variance, 0.0);
#if defined(__x86_64__)
	__asm__ volatile("sqrtsd %1, %0" : "=x"(stddev) : "x"(stddev));
#elif defined(__aarch64__)
	__asm__ volatile("fsqrt %d0, %d1" : "=w"(stddev) : "w"(stddev));
#endif
	double alignments = (double)pair_count(in.num);
	double dp_cells = ((double)sum * sum - (double)sum_sq) / 2.0;
	double aps = alignments / g_times.align;

	char buf[BUF_SIZE];
	psection("Performance Summary");
	pinfo("Dataset Statistics");
	pinfom("Sequence count: %u", in.num);
	pinfom("Average sequence length: %.2f", avg);
	bench_format_magnitude(buf, sum);
	pinfom("Total sequence length: %s (%u)", buf, sum);
	pinfom("Sequence length range: [%u, %u]", in_min, in.max);
	pinfom("Sequence length stddev: %.2f", stddev);
	pinfol("Sequence length CV: %.2f%%", stddev / avg * 100.0);
	print("");
	pinfo("Alignment Workload");
	bench_format_magnitude(buf, alignments);
	pinfom("Pairwise alignments: %s (%.0f)", buf, alignments);
	bench_format_magnitude(buf, dp_cells);
	pinfom("Logical DP cells: %s (%.0f)", buf, dp_cells);
	pinfol("Average DP cells per alignment: %.2f", dp_cells / alignments);
	print("");
	pinfo("Timing Breakdown");
	bench_print_section("Input", g_times.input);
	if (g_times.filter > 0.0)
		bench_print_section("Filtering", g_times.filter);
	bench_print_section("Alignment", g_times.align);
	if (g_times.output > 0.0)
		bench_print_section("Output", g_times.output);
	bench_format_time(buf, g_times.total);
	pinfol("Total: %s", buf);
	print("");
	pinfo("Throughput");
	bench_format_magnitude(buf, aps);
	pinfom("Alignments per second: %s (%.2f)", buf, aps);
	pinfol("Logical GCUPS: %.3f", dp_cells / g_times.align / 1e9);
}

static void print_benchmark(void)
{
	pinfo("Benchmarking mode: Enabled");
}

ARGS_EXTERN(compression);

ARGUMENT(benchmark) = {
	.opt = 'B',
	.lopt = "benchmark",
	.help = "Enable timing of various steps",
	.set = &mode_benchmark,
	.action_callback = print_benchmark,
	.action_phase = ARG_CALLBACK_IF_SET,
	.help_order = ARG_ORDER_AFTER(&compression),
};
