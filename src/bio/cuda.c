#include <args.h>
#include <float.h>
#include <print.h>
#include <progress.h>
#include <string.h>
#include <stdlib.h>

#include "bio/align.h"
#include "bio/kernels.cuh"
#include "bio/method.h"
#include "io/input.h"
#include "io/output.h"
#include "system/os.h"
#include "util/benchmark.h"
#include "util/macros.h"

constexpr usz codes_padding = sizeof(size_t);
constexpr usz batch_pairs = 64 << 20;
constexpr usz batch_cells = (usz)1 << 35;
constexpr usz profile_bytes = 64 << 20;
constexpr usz profile_row_bytes = PROF_CODES * sizeof(int);
constexpr usz profile_grid_max = 1 << 12;
constexpr usz probe_pairs = 1 << 16;
constexpr usz probe_min_ratio = 200; /* TODO: Tune */
constexpr double probe_at[] = { 0.71, 0.41, 0.91 }; /* TODO: Tune */
constexpr u32 probe_rounds = sizeof(probe_at) / sizeof(*probe_at);
constexpr float probe_margin = 1.1f; /* TODO: Tune */

static const struct {
	enum kernel_type type;
	const char *suffix;
} kernel_variants[] = {
#define X(variant, width) { KERNEL_##variant, #variant #width },
	KERNEL_VARIANTS(X)
#undef X
};
constexpr usz variant_n = sizeof(kernel_variants) / sizeof(*kernel_variants);

#ifdef _WIN32
#define CuDLL "nvcuda.dll"
#define CuFN __stdcall
#else
#define CuDLL "libcuda.so.1"
#define CuFN
#endif

typedef int CUresult;
typedef int CUdevice;
typedef uintptr_t CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef void(CuFN *CUhostFn)(void *);

constexpr unsigned CU_STREAM_DEFAULT = 0;
constexpr unsigned CU_EVENT_DISABLE_TIMING = 0x2;

#define cuCtxCreate cuCtxCreate_v2
#define cuModuleGetGlobal cuModuleGetGlobal_v2
#define cuMemGetInfo cuMemGetInfo_v2
#define cuMemAlloc cuMemAlloc_v2
#define cuMemcpyHtoD cuMemcpyHtoD_v2
#define cuMemcpyDtoH cuMemcpyDtoH_v2
#define cuMemcpyDtoHAsync cuMemcpyDtoHAsync_v2
#define cuMemFree cuMemFree_v2
#define cuStreamDestroy cuStreamDestroy_v2
#define cuCtxDestroy cuCtxDestroy_v2
#define cuEventDestroy cuEventDestroy_v2

#define CU_FUNCS(X)                                                          \
	X(cuGetErrorString, (CUresult, const char **str))                    \
	X(cuInit, (unsigned flags))                                          \
	X(cuDeviceGetCount, (int *count))                                    \
	X(cuDeviceGet, (CUdevice *, int ordinal))                            \
	X(cuCtxCreate, (CUcontext *, unsigned flags, CUdevice))              \
	X(cuModuleLoadData, (CUmodule *, const void *data))                  \
	X(cuModuleGetFunction, (CUfunction *, CUmodule, const char *))       \
	X(cuModuleGetGlobal, (CUdeviceptr *, usz *, CUmodule, const char *)) \
	X(cuOccupancyMaxPotentialBlockSize,                                  \
	  (int *grid_min, int *blocks, CUfunction, void *, usz, int limit))  \
	X(cuStreamCreate, (CUstream *, unsigned flags))                      \
	X(cuEventCreate, (CUevent *, unsigned flags))                        \
	X(cuMemGetInfo, (usz * free, usz * total))                           \
	X(cuMemAlloc, (CUdeviceptr *, usz))                                  \
	X(cuMemcpyHtoD, (CUdeviceptr, const void *, usz))                    \
	X(cuMemcpyDtoH, (void *, CUdeviceptr, usz))                          \
	X(cuMemcpyDtoHAsync, (void *, CUdeviceptr, usz, CUstream))           \
	X(cuLaunchKernel,                                                    \
	  (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,     \
	   unsigned, unsigned, CUstream, void **, void **))                  \
	X(cuLaunchHostFunc, (CUstream, CUhostFn, void *))                    \
	X(cuCtxSynchronize, (void))                                          \
	X(cuStreamWaitEvent, (CUstream, CUevent, unsigned flags))            \
	X(cuEventRecord, (CUevent, CUstream))                                \
	X(cuEventElapsedTime, (float *ms, CUevent, CUevent))                 \
	X(cuMemFree, (CUdeviceptr))                                          \
	X(cuStreamDestroy, (CUstream))                                       \
	X(cuEventDestroy, (CUevent))                                         \
	X(cuModuleUnload, (CUmodule))                                        \
	X(cuCtxDestroy, (CUcontext))

#define X(name, args) static CuFN CUresult(*name) args;
CU_FUNCS(X)
#undef X

#define CALL(function)                               \
	do {                                         \
		CUresult err = (function);           \
		if (err) {                           \
			const char *msg;             \
			cuGetErrorString(err, &msg); \
			perr("CUDA: %s", msg);       \
			goto cuda_error;             \
		}                                    \
	} while (0)

static struct gpu_nvidia {
	void *dll;
	CUcontext context;
	CUmodule module;
	CUfunction profile;
	CUfunction kernel[variant_n];
	int grid[variant_n];
	int block[variant_n];
	CUstream compute;
	CUstream memory;
	CUevent launch[2];
	CUevent copy[2];
	CUevent timer[2];
	CUdeviceptr constants;
	CUdevice device;
} cu;

bool cuda_disable;

static void cuda_free(void)
{
	for (u32 b = 0; b < 2; b++) {
		cuEventDestroy(cu.launch[b]);
		cuEventDestroy(cu.copy[b]);
		cuEventDestroy(cu.timer[b]);
	}
	cuStreamDestroy(cu.memory);
	cuStreamDestroy(cu.compute);
	cuModuleUnload(cu.module);
	cuCtxDestroy(cu.context);
	dll_close(cu.dll);
	memset(&cu, 0, sizeof(cu));
}

static struct arg_callback cuda_init(void)
{
	if (!ALIGNER)
		return ARG_VALID();

	if (!ALIGNER->gpu_kernel)
		goto cuda_not_found;

	cu.dll = dll_open(CuDLL);
	if (!cu.dll)
		goto cuda_not_found;

	bool loaded = true;
#define STR(FN) #FN
#define X(FN, _) loaded &= !!(FN = dll_sym(cu.dll, STR(FN)));
	CU_FUNCS(X)
#undef X
#undef STR
	if (!loaded) {
		dll_close(cu.dll);
		cu.dll = nullptr;
		goto cuda_not_found;
	}

	int count = 0;
	if (cuInit(0) || cuDeviceGetCount(&count) || !count) {
		pwarn("No CUDA Devices found, defaulting to CPU-only");
		goto cuda_not_found;
	}

	/* TODO: Allow Multi-Device Execution */
	CALL(cuDeviceGet(&cu.device, 0));
	CALL(cuCtxCreate(&cu.context, 0, cu.device));
	static const unsigned char kernels[] = {
#embed "../generated/kernels.fatbin"
	};
	CALL(cuModuleLoadData(&cu.module, kernels));
	usz constants_size = 0;
	CALL(cuModuleGetGlobal(&cu.constants, &constants_size, cu.module, "C"));
	if (constants_size != sizeof(struct constants)) {
		perr("CUDA Kernel got corrupted, please report this");
		goto cuda_error;
	}
	CALL(cuModuleGetFunction(&cu.profile, cu.module, "kernel_profile"));
	for (usz v = 0; v < variant_n; v++) {
		char name[64];
		snprintf(name, sizeof(name), "%s_%s", ALIGNER->gpu_kernel,
			 kernel_variants[v].suffix);
		CALL(cuModuleGetFunction(&cu.kernel[v], cu.module, name));
		CALL(cuOccupancyMaxPotentialBlockSize(
			&cu.grid[v], &cu.block[v], cu.kernel[v], NULL, 0, 0));
	}
	CALL(cuStreamCreate(&cu.compute, CU_STREAM_DEFAULT));
	CALL(cuStreamCreate(&cu.memory, CU_STREAM_DEFAULT));
	for (u32 b = 0; b < 2; b++) {
		CALL(cuEventCreate(&cu.launch[b], CU_EVENT_DISABLE_TIMING));
		CALL(cuEventCreate(&cu.copy[b], CU_EVENT_DISABLE_TIMING));
		CALL(cuEventCreate(&cu.timer[b], 0));
	}
	atexit(cuda_free);
	return ARG_VALID();
cuda_error:
	if (!print_Yn("Would you like to switch to non-CUDA (CPU)?"))
		return ARG_INVALID("You can also pass --no-cuda");
cuda_not_found:
	cuda_disable = true;
	return ARG_VALID();
}

usz memory_gpu(void)
{
	if (cuda_disable)
		return 0;
	usz free = 0, total = 0;
	CALL(cuMemGetInfo(&free, &total));
	return free;
cuda_error:
	cuda_disable = print_Yn("Would you like to switch to non-CUDA (CPU)?");
	if (!cuda_disable)
		exit(EXIT_FAILURE);
	return 0;
}

static void CuFN cuda_progress(void *amount)
{
	progress_add((usz)amount);
}

struct cuda_launch {
	usz variant, threads;
	usz first, end;
	CUdeviceptr scores, edges, prof;
	float *wait_ms;
};

static CUresult cuda_kernel_launch(const struct cuda_launch *l)
{
#define TRY(function)                      \
	do {                               \
		CUresult err = (function); \
		if (err)                   \
			return err;        \
	} while (0)

	struct kernel_args args = {
		.scores = (s32 *)l->scores,
		.edges = (void *)l->edges,
		.prof = (int *)l->prof,
		.first = (u32)l->first,
		.cols = (u32)(l->end - l->first),
		.start = pair_count(l->first),
		.count = pair_count(l->end) - pair_count(l->first),
	};
	void *params[] = { &args };

	usz words = (usz)args.cols * SUB_DIM;
	unsigned grid = min((words + PROFILE_BLOCK - 1) / PROFILE_BLOCK,
			    profile_grid_max);
	if (kernel_variants[l->variant].type == KERNEL_PROFILE)
		TRY(cuLaunchKernel(cu.profile, grid, 1, 1, PROFILE_BLOCK, 1, 1,
				   0, cu.compute, params, NULL));

	unsigned block = cu.block[l->variant];
	grid = min((usz)cu.grid[l->variant], l->threads / block);
	if (l->wait_ms)
		TRY(cuEventRecord(cu.timer[0], cu.compute));
	TRY(cuLaunchKernel(cu.kernel[l->variant], grid, 1, 1, block, 1, 1, 0,
			   cu.compute, params, NULL));
	if (!l->wait_ms)
		return 0;
	TRY(cuEventRecord(cu.timer[1], cu.compute));
	TRY(cuCtxSynchronize());
	return cuEventElapsedTime(l->wait_ms, cu.timer[0], cu.timer[1]);
#undef TRY
}

struct cuda_limits {
	usz max_pairs, max_tiles;
	usz min_pairs, max_cells;
};

static usz cuda_batch_end(struct input in, usz first, struct cuda_limits lim)
{
	usz first_pair = pair_count(first);
	usz first_row = profile_row(in.meta[first], first);
	usz cells = 0;
	usz end = first;
add_column:
	cells += ((usz)in.meta[end].off - end) * in.meta[end].len;
	end++;
	if (end == in.num)
		return end;

	usz pairs = pair_count(end) - first_pair;
	bool cells_add = cells < lim.max_cells;
	bool pairs_add = pairs < lim.min_pairs;
	usz pairs_next = pair_count(end + 1) - first_pair;
	usz tiles_next = profile_row(in.meta[end], end) +
			 profile_tiles(in.meta[end].len) - first_row;
	bool scores = pairs_next <= lim.max_pairs;
	bool profile = tiles_next <= lim.max_tiles;

	if ((cells_add || pairs_add) && scores && profile)
		goto add_column;
	return end;
}

bool align_cuda(struct input in, struct output out)
{
	struct constants C = {
		.num = in.num,
		.pen = GAP_PEN,
		.opn = GAP_OPN,
		.ext = GAP_EXT,
	};
	memcpy(C.sub, SUB, sizeof(SUB));

	bool fits = true;
	for (u32 s = 0; s < SUB_DIM * SUB_DIM; s++)
		fits &= C.sub[s] >= INT8_MIN && C.sub[s] <= INT8_MAX;
	if (!fits) {
		perr("Substitution matrix scores exceed CUDA limits");
		goto cuda_error_disable;
	}

	bench_align_start();
	bool success = false;
	usz num = in.num;
	usz pairs = pair_count(num);
	s32 *mat = out.matrix;
	u32 nb = 0;
	CUdeviceptr codes = {}, meta = {}, order = {}, edges = {}, prof = {};
	CUdeviceptr scores[2] = {};

	usz codes_size;
	u8 *h_codes = sequences_encode(in, &codes_size);
	u32 *h_order = malloc(byteof(h_order, num));
	if (!h_codes || !h_order) {
		perr("Out of memory for CUDA Sequence Alignment");
		goto cuda_error;
	}

	u64 keys[WINDOW_MAX];
	for (usz base = 0; base < num; base += WINDOW_MAX) {
		usz n = min(WINDOW_MAX, num - base);
		window_sort(in.meta, base, n, keys);
		for (usz k = 0; k < n; k++)
			h_order[base + k] = (u32)keys[k];
	}

	CALL(cuMemAlloc(&meta, byteof(in.meta, num)));
	CALL(cuMemAlloc(&order, byteof(h_order, num)));
	CALL(cuMemAlloc(&codes, codes_size + codes_padding));
	CALL(cuMemcpyHtoD(meta, in.meta, byteof(in.meta, num)));
	CALL(cuMemcpyHtoD(order, h_order, byteof(h_order, num)));
	CALL(cuMemcpyHtoD(codes, h_codes, codes_size));
	C.meta = (struct meta *)meta;
	C.order = (u32 *)order;
	C.codes = (u8 *)codes;
	CALL(cuMemcpyHtoD(cu.constants, &C, sizeof(C)));

	usz avail = 0, total = 0;
	CALL(cuMemGetInfo(&avail, &total));
	pverb("GPU: %.2f GiB free / %.2f GiB total",
	      (double)avail / (double)GiB, (double)total / (double)GiB);

	usz threads_size = sizeof(*mat) * profile_tiles(in.max) * TILE_ROWS * 2;
	usz threads = 0;
	for (usz v = 0; v < variant_n; v++)
		threads = max(threads, (usz)cu.grid[v] * cu.block[v]);
	threads = min(threads, avail / 4 / threads_size);
	if (threads < (usz)cu.block[0]) {
		perr("Not enough CUDA Device memory for alignment");
		goto cuda_error;
	}
	CALL(cuMemAlloc(&edges, threads * threads_size));

	usz max_tiles = profile_tiles(in.max);
	usz p_rows = profile_row(in.meta[num - 1], num - 1) + max_tiles;
	p_rows = min(p_rows, max(profile_bytes / profile_row_bytes, max_tiles));
	CALL(cuMemAlloc(&prof, p_rows * profile_row_bytes));

	CALL(cuMemGetInfo(&avail, &total));
	usz fit = avail / 4 * 3 / sizeof(*mat);
	bool full = mat && pairs <= fit;
	bool stream = mat && !full;
	usz cap = min(max(num, batch_pairs), pairs);
	if (!full)
		cap = min(cap, fit / (stream ? 2 : 1));
	if (cap < num - 1) {
		perr("Not enough CUDA Device memory for alignment");
		goto cuda_error;
	}
	for (; nb < (stream ? 2 : 1); nb++)
		CALL(cuMemAlloc(&scores[nb], byteof(mat, full ? pairs : cap)));

	struct cuda_launch run = {
		.threads = threads,
		.scores = scores[0],
		.edges = edges,
		.prof = prof,
	};
	struct cuda_limits limits = {
		.max_pairs = cap,
		.max_tiles = p_rows,
		.min_pairs = probe_pairs,
	};
	usz best = 0;
	float c[variant_n] = {}; /* cost */
	for (usz v = 0; v < variant_n; v++)
		c[v] = threads < (usz)cu.block[v] ? FLT_MAX : 0;

	bool tune = pairs / probe_min_ratio >= probe_pairs;
	for (u32 round = 0; tune && round < probe_rounds; round++) {
		run.first = max((usz)(probe_at[round] * (double)num), 1);
		run.end = cuda_batch_end(in, run.first, limits);
		if (!round) /* warmup */
			CALL(cuda_kernel_launch(&run));

		for (usz v = 0; v < variant_n; v++) {
			if (c[v] == FLT_MAX)
				continue;
			float ms;
			run.variant = v;
			run.wait_ms = &ms;
			CALL(cuda_kernel_launch(&run));
			c[v] += ms;
		}
		for (usz v = 0; v < variant_n; v++)
			best = c[v] < c[best] ? v : best;
		for (usz v = 0; v < variant_n; v++)
			c[v] = c[v] > c[best] * probe_margin ? FLT_MAX : c[v];
	}
	pverb("Using CUDA Kernel: %s", kernel_variants[best].suffix);

	bench_align_end();
	pinfo("Performing %zu pairwise alignments", pairs);
	progress_start(pairs, 1, "Aligning sequences");
	bench_align_start();

	run.variant = best;
	run.wait_ms = nullptr;
	limits.min_pairs = threads * 4;
	limits.max_cells = batch_cells;
	u32 active = 0;
	usz done_at = 0, done = 0;
	for (usz first = 1; first < num; first = run.end) {
		usz off = pair_count(first);
		run.first = first;
		run.end = cuda_batch_end(in, first, limits);
		usz prog = pair_count(run.end) - off;
		run.scores = scores[active] + (full ? off * sizeof(*mat) : 0);

		if (stream)
			CALL(cuStreamWaitEvent(cu.compute, cu.copy[active], 0));
		CALL(cuda_kernel_launch(&run));
		CALL(cuLaunchHostFunc(cu.compute, cuda_progress, (void *)prog));
		if (!stream)
			continue;
		CALL(cuEventRecord(cu.launch[active], cu.compute));

		if (done) {
			u32 prev = active ^ 1;
			CALL(cuStreamWaitEvent(cu.memory, cu.launch[prev], 0));
			CALL(cuMemcpyDtoHAsync(mat + done_at, scores[prev],
					       byteof(mat, done), cu.memory));
			CALL(cuEventRecord(cu.copy[prev], cu.memory));
		}
		done_at = off;
		done = prog;
		active ^= 1;
	}

	CALL(cuCtxSynchronize());
	if (mat)
		CALL(cuMemcpyDtoH(mat + (full ? 0 : done_at),
				  scores[full ? 0 : active ^ 1],
				  byteof(mat, full ? pairs : done)));

	bench_align_end();
	success = true;
cuda_error:
	if (!success)
		cuCtxSynchronize();
	progress_end(success);
	for (u32 b = 0; b < nb; b++)
		cuMemFree(scores[b]);
	cuMemFree(prof);
	cuMemFree(edges);
	cuMemFree(codes);
	cuMemFree(order);
	cuMemFree(meta);
	free(h_order);
	free(h_codes);
	if (success) {
		bench_align_print();
		return true;
	}
cuda_error_disable:
	cuda_disable = print_Yn("Would you like to switch to non-CUDA (CPU)?");
	return cuda_disable ? align_cpu(in, out) : false;
}

static void print_cuda_enabled(void)
{
	pinfom("CUDA: Enabled");
}

ARGS_EXTERN(align_method, compression, threads);

ARGUMENT(disable_cuda) = {
	.opt = 'C',
	.lopt = "no-cuda",
	.help = "Disable CUDA (if available)",
	.set = &cuda_disable,
	.validate_callback = cuda_init,
	.validate_phase = ARG_CALLBACK_IF_UNSET,
	.validate_order = ARG_ORDER_AFTER(&align_method),
	.action_callback = print_cuda_enabled,
	.action_phase = ARG_CALLBACK_IF_UNSET,
	.action_order = ARG_ORDER_AFTER(&compression),
	.help_order = ARG_ORDER_AFTER(&threads),
};
