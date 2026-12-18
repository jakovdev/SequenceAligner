#ifdef _WIN32
#include <direct.h>
#include <libloaderapi.h>
#include <malloc.h>
#include <process.h>
#include <windef.h>
#include <winbase.h>
typedef HANDLE pthread_t;
typedef CRITICAL_SECTION pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;
#define THREAD_RET unsigned __stdcall
#define pthread_mutex_init(m, _) InitializeCriticalSection(m)
#define pthread_mutex_lock(m) EnterCriticalSection(m)
#define pthread_mutex_unlock(m) LeaveCriticalSection(m)
#define pthread_mutex_destroy(m) DeleteCriticalSection(m)
#define pthread_cond_init(c, _) InitializeConditionVariable(c)
#define pthread_cond_wait(c, m) SleepConditionVariableCS(c, m, INFINITE)
#define pthread_cond_signal(c) WakeConditionVariable(c)
#define pthread_cond_broadcast(c) WakeAllConditionVariable(c)
#define pthread_cond_destroy(c)
#else
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <fcntl.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/param.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <time.h>
#include <unistd.h>
#define THREAD_RET void *
#ifndef PATH_MAX
#define PATH_MAX _POSIX_PATH_MAX
#endif
#define MAX_PATH PATH_MAX
#endif

#include <args.h>
#include <errno.h>
#include <print.h>
#include <string.h>
#include <stdlib.h>
#include <omp.h>

#include "system/os.h"
#include "util/macros.h"

void *alloc_mmap(usz bytes, bool tmpfile)
{
#ifdef _WIN32
	bytes += sizeof(usz) * 2;
	if (bytes > LONG_LONG_MAX) {
		pdev("alloc_mmap bytes parameter exceeds maximum supported size");
		perr("Internal error creating temporary file");
		return nullptr;
	}

	usz *m;
	if (!tmpfile) {
		DWORD flAllocationType = MEM_RESERVE | MEM_COMMIT;
		/* usz alignment = GetLargePageMinimum();
		if (alignment) {
			flAllocationType |= MEM_LARGE_PAGES;
			bytes = (bytes + alignment - 1) / alignment * alignment;
		} */
		m = VirtualAlloc(NULL, bytes, flAllocationType, PAGE_READWRITE);
		goto m_check_return;
	}

	char dir[MAX_PATH] = {};
	char name[MAX_PATH] = {};

	DWORD dir_len = GetTempPathA(MAX_PATH, dir);
	if (!dir_len || dir_len >= MAX_PATH) {
		perr("Could not retrieve the temporary directory path");
		return nullptr;
	}

	if (!GetTempFileNameA(dir, "sqa", 0, name)) {
		perr("Could not create a temporary file name");
		return nullptr;
	}

	HANDLE fd = CreateFileA(
		name, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
		FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
	if (fd == INVALID_HANDLE_VALUE) {
		perr("Could not create a temporary file");
		return nullptr;
	}

	LARGE_INTEGER sz;
	sz.QuadPart = bytes;
	if (!SetFilePointerEx(fd, sz, NULL, FILE_BEGIN) || !SetEndOfFile(fd)) {
		perr("Could not create %zu byte temporary file", bytes);
		CloseHandle(fd);
		return NULL;
	}

	HANDLE fm = CreateFileMappingA(fd, NULL, PAGE_READWRITE, 0, 0, NULL);
	CloseHandle(fd);
	if (!fm) {
		perr("Could not create temporary file mapping");
		return nullptr;
	}

	m = MapViewOfFile(fm, FILE_MAP_ALL_ACCESS, 0, 0, 0);
	CloseHandle(fm);
m_check_return:
	if (!m) {
		perr("Could not allocate %zu bytes", bytes);
		return nullptr;
	}

	m[0] = tmpfile;
	m[1] = bytes;
	return m + 2;
#else
	bytes += sizeof(usz);
	if (bytes > LONG_MAX) {
		pdev("alloc_mmap bytes parameter exceeds maximum supported size");
		perr("Internal error creating temporary file");
		return nullptr;
	}

	int fd = -1;
	int flags = MAP_PRIVATE | MAP_ANONYMOUS;
	if (tmpfile) {
		flags = MAP_SHARED;
		fd = open("/tmp", O_TMPFILE | O_RDWR, S_IRUSR | S_IWUSR);
		if (fd == -1) {
			perr("Could not create a temporary file");
			return nullptr;
		}

		if (ftruncate(fd, bytes) == -1) {
			perr("Could not create %zu byte temporary file", bytes);
			close(fd);
			return nullptr;
		}
	}

	usz *m = mmap(NULL, bytes, PROT_READ | PROT_WRITE, flags, fd, 0);
	if (fd != -1)
		close(fd);
	if (m == MAP_FAILED) {
		perr("Could not allocate %zu bytes", bytes);
		return nullptr;
	}
	madvise(m, bytes, MADV_RANDOM);
	madvise(m, bytes, MADV_HUGEPAGE);
	madvise(m, bytes, MADV_DONTFORK);
	madvise(m, bytes, MADV_DONTDUMP);
	m[0] = bytes;
	return m + 1;
#endif
}

void free_mmap(void *alloced_mmap)
{
	if (!alloced_mmap)
		return;
	usz *m = (usz *)alloced_mmap - 1;
#ifdef _WIN32
	usz *t = m - 1;
	*t ? UnmapViewOfFile(t) : VirtualFree(t, 0, MEM_RELEASE);
#else
	munmap(m, *m);
#endif
}

void *copy_file(const char *path, void **end, usz alignment)
{
#ifdef _WIN32
	HANDLE fd = CreateFileA(
		path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
		FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
	if (fd == INVALID_HANDLE_VALUE) {
		perr("Could not open file: %s", file_name(path));
		return nullptr;
	}

	LARGE_INTEGER st;
	if (!GetFileSizeEx(fd, &st) || !st.QuadPart) {
		perr("Failed to get file size or empty: %s", file_name(path));
		CloseHandle(fd);
		return nullptr;
	}

	usz size = st.QuadPart;
	void *buf = alloc_al(alignment, size + 1);
	if (!buf) {
		perr("Out of memory for file: %s", file_name(path));
		CloseHandle(fd);
		return nullptr;
	}

	for (usz done = 0; done < size;) {
		DWORD got = 0;
		DWORD want = (DWORD)min(size - done, (usz)1 << 30);
		if (!ReadFile(fd, buf + done, want, &got, NULL) || !got) {
			perr("Could not read file: %s", file_name(path));
			free_al(buf);
			CloseHandle(fd);
			return nullptr;
		}
		done += got;
	}
	CloseHandle(fd);
	*end = buf + size;
#else
	int fd = open(path, O_RDONLY);
	if (fd < 0) {
		perr("Could not open file: %s", file_name(path));
		return nullptr;
	}

	struct stat st;
	if (fstat(fd, &st) < 0 || st.st_size == 0) {
		perr("Failed to stat or empty: %s", file_name(path));
		close(fd);
		return nullptr;
	}

	usz size = st.st_size;
	void *buf = alloc_al(alignment, size + 1);
	if (!buf) {
		perr("Out of memory for file: %s", file_name(path));
		close(fd);
		return nullptr;
	}

	posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
	for (usz done = 0; done < size;) {
		ssize_t got = pread(fd, buf + done, size - done, done);
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0) {
			perr("Could not read file: %s", file_name(path));
			free_al(buf);
			close(fd);
			return nullptr;
		}
		done += got;
	}
	close(fd);
	*end = buf + size;
#endif
	return buf;
}

#ifdef _WIN32
static double FREQ_INV;

[[gnu::constructor]]
static void time_init(void)
{
	LARGE_INTEGER freq;
	QueryPerformanceFrequency(&freq);
	FREQ_INV = 1.0 / (double)freq.QuadPart;
}

double time_current(void)
{
	LARGE_INTEGER count;
	QueryPerformanceCounter(&count);
	return (double)count.QuadPart * FREQ_INV;
}

#else

double time_current(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#endif

usz memory_cpu(void)
{
	usz available_mem = 0;
#ifdef _WIN32
	MEMORYSTATUSEX status;
	status.dwLength = sizeof(status);
	GlobalMemoryStatusEx(&status);
	available_mem = status.ullAvailPhys;
#else
	FILE *fp = fopen("/proc/meminfo", "r");
	if (!fp)
		goto file_error;

	char line[256];
	while (fgets(line, sizeof(line), fp)) {
		if (strncmp(line, "MemAvailable:", 13) == 0) {
			char *endptr;
			auto val = strtoull(line + 13, &endptr, 10);
			if (endptr != line + 13) {
				available_mem = val * KiB;
				break;
			}
		}
	}
	fclose(fp);
file_error:
	if (!available_mem) {
		struct sysinfo info;
		if (sysinfo(&info) == 0)
			available_mem = info.freeram * info.mem_unit;
	}
#endif
	return available_mem;
}

void free_al(void *ptr)
{
#ifdef _WIN32
	_aligned_free(ptr);
#else
	free(ptr);
#endif
}

void *alloc_al(usz alignment, usz bytes)
{
	bytes = (bytes + alignment - 1) / alignment * alignment;
#ifdef _WIN32
	return _aligned_malloc(bytes, alignment);
#else
	return aligned_alloc(alignment, bytes);
#endif
}

void *dll_open(const char *name)
{
#ifdef _WIN32
	return LoadLibraryA(name);
#else
	return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

void *dll_sym(void *restrict dll, const char *restrict symbol)
{
#ifdef _WIN32
	return GetProcAddress(dll, symbol);
#else
	return dlsym(dll, symbol);
#endif
}

bool dll_close(void *dll)
{
#ifdef _WIN32
	return FreeLibrary(dll);
#else
	return !dlclose(dll);
#endif
}

const char *file_name(const char *path)
{
	const char *name1 = strrchr(path, '/');
#ifdef _WIN32
	const char *name2 = strrchr(path, '\\');
	if (!name1)
		name1 = name2;
	else if (name2)
		name1 = max(name1, name2);
#endif
	return name1 ? name1 + 1 : path;
}

bool path_special_exists(const char *path)
{
	if (!*path)
		return false;
#ifdef _WIN32
	DWORD attr = GetFileAttributesA(path);
	if (attr == INVALID_FILE_ATTRIBUTES)
		return false;

	return (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
	struct stat st;
	if (lstat(path, &st) != 0)
		return false;

	return (S_ISDIR(st.st_mode) || S_ISCHR(st.st_mode) ||
		S_ISBLK(st.st_mode) || S_ISFIFO(st.st_mode) ||
		S_ISSOCK(st.st_mode));
#endif
}

bool path_file_exists(const char *path)
{
	if (!*path)
		return false;
#ifdef _WIN32
	return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
#else
	struct stat st;
	if (lstat(path, &st) != 0)
		return false;

	return (S_ISREG(st.st_mode) || S_ISLNK(st.st_mode));
#endif
}

[[gnu::nonnull]]
static const char *find_last_sep(const char *path)
{
	const char *last1 = strrchr(path, '/');
#ifdef _WIN32
	const char *last2 = strrchr(path, '\\');
	if (!last1)
		return last2;

	if (!last2)
		return last1;

	return max(last1, last2);
#else
	return last1;
#endif
}

bool path_directories_create(const char *path)
{
	if (!*path)
		return false;

	const char *last_sep = find_last_sep(path);
	if (!last_sep)
		return true;

	usz dir_len = last_sep - path;
	if (dir_len == 0)
		return true;

	char *dirbuf = malloc(byteof(dirbuf, dir_len + 1));
	if (!dirbuf)
		return false;

	memcpy(dirbuf, path, dir_len);
	dirbuf[dir_len] = '\0';

	char *p = dirbuf;
#ifdef _WIN32
	if (*p == '/' || *p == '\\')
		p++;
#else
	if (*p == '/')
		p++;
#endif
	int retval;
	for (; *p; ++p) {
#ifdef _WIN32
		if (*p != '/' && *p != '\\')
			continue;
#else
		if (*p != '/')
			continue;
#endif
		char saved = *p;
		*p = '\0';

#ifdef _WIN32
		retval = _mkdir(dirbuf);
#else
		retval = mkdir(dirbuf, 0755);
#endif
		if (retval < 0 && errno != EEXIST) {
			free(dirbuf);
			return false;
		}

		*p = saved;
	}

#ifdef _WIN32
	retval = _mkdir(dirbuf);
#else
	retval = mkdir(dirbuf, 0755);
#endif
	if (retval < 0 && errno != EEXIST) {
		free(dirbuf);
		return false;
	}

	free(dirbuf);
	return true;
}

struct arg_callback parse_path(const char *str, void *dest)
{
	if (strnlen(str, MAX_PATH + 1) > MAX_PATH)
		return ARG_INVALID("File path is too long");

	if (path_special_exists(str))
		return ARG_INVALID("Path is a directory or non-regular file");

	*(const char **)dest = str;
	return ARG_VALID();
}

ARG_PARSE_UL(parse_threads, 10, int, (int), val <= 1024, "Invalid thread count")

int THREAD_NUM;

static struct {
	pthread_t *threads;
	pthread_mutex_t mutex;
	pthread_cond_t work;
	pthread_cond_t done;
	uhz count;
	uhz pending;
	void (*fn)(void *);
	void *arg;
	uhz generation;
	bool stop;
} pool;

static void cleanup_threads(void)
{
	pthread_mutex_lock(&pool.mutex);
	pool.stop = true;
	pthread_cond_broadcast(&pool.work);
	pthread_mutex_unlock(&pool.mutex);

	for (uhz i = 0; i < pool.count; i++) {
#ifdef _WIN32
		WaitForSingleObject(pool.threads[i], INFINITE);
		CloseHandle(pool.threads[i]);
#else
		pthread_join(pool.threads[i], NULL);
#endif
	}

	free(pool.threads);
	pool.threads = NULL;
	pool.count = 0;
	pthread_cond_destroy(&pool.done);
	pthread_cond_destroy(&pool.work);
	pthread_mutex_destroy(&pool.mutex);
}

static THREAD_RET worker(void *)
{
	uhz generation = 0;
	while (true) {
		pthread_mutex_lock(&pool.mutex);
		while (!pool.stop && generation == pool.generation)
			pthread_cond_wait(&pool.work, &pool.mutex);
		if (pool.stop) {
			pthread_mutex_unlock(&pool.mutex);
			break;
		}
		generation = pool.generation;
		void (*fn)(void *) = pool.fn;
		void *arg = pool.arg;
		pthread_mutex_unlock(&pool.mutex);
		fn(arg);
		pthread_mutex_lock(&pool.mutex);
		if (--pool.pending == 0)
			pthread_cond_signal(&pool.done);
		pthread_mutex_unlock(&pool.mutex);
	}
	return 0;
}

static struct arg_callback validate_threads(void)
{
	if (THREAD_NUM > 0)
		goto thread_pool;
#ifdef _WIN32
	int n = 0;
	DWORD_PTR proc, sys;
	if (GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys))
		n = __builtin_popcountll((unsigned long long)proc);
	if (n < 1) {
		SYSTEM_INFO si;
		GetSystemInfo(&si);
		n = si.dwNumberOfProcessors;
	}
#else
	long n = 0;
	cpu_set_t set;
	if (sched_getaffinity(0, sizeof(set), &set) == 0)
		n = CPU_COUNT(&set);
	if (n < 1)
		n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
	THREAD_NUM = n < 1 ? 1 : n;
thread_pool:
	uhz count = THREAD_NUM - 1;
	if (!count)
		return ARG_VALID();

	pool.threads = malloc(byteof(pool.threads, count));
	if (!pool.threads)
		return ARG_INVALID("Out of memory for thread pool");

	atexit(cleanup_threads);
	pthread_mutex_init(&pool.mutex, NULL);
	pthread_cond_init(&pool.work, NULL);
	pthread_cond_init(&pool.done, NULL);
	for (uhz i = 0; i < count; i++) {
#ifdef _WIN32
		uintptr_t h = _beginthreadex(NULL, 0, worker, NULL, 0, NULL);
		if (!h)
			return ARG_INVALID("Failed to create a thread");
		pool.threads[i] = (pthread_t)h;
#else
		if (pthread_create(&pool.threads[i], NULL, worker, NULL) != 0)
			return ARG_INVALID("Failed to create a thread");
#endif
		pool.count++;
	}

	return ARG_VALID();
}

bool parallelize(void (*fn)(void *), void *arg)
{
	if (!pool.count) {
		fn(arg);
		return true;
	}

	pthread_mutex_lock(&pool.mutex);
	pool.fn = fn;
	pool.arg = arg;
	pool.pending = pool.count;
	pool.generation++;
	pthread_cond_broadcast(&pool.work);
	pthread_mutex_unlock(&pool.mutex);
	fn(arg);
	pthread_mutex_lock(&pool.mutex);
	while (pool.pending)
		pthread_cond_wait(&pool.done, &pool.mutex);
	pthread_mutex_unlock(&pool.mutex);
	return true;
}

static void print_threads(void)
{
	pinfol("CPU Threads: %d", THREAD_NUM);
}

ARGS_EXTERN(disable_cuda, benchmark);

ARGUMENT(threads) = {
	.opt = 'T',
	.lopt = "threads",
	.help = "Number of threads (0 = auto)",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.dest = &THREAD_NUM,
	.parse_callback = parse_threads,
	.validate_callback = validate_threads,
	.action_callback = print_threads,
	.action_order = ARG_ORDER_AFTER(&disable_cuda),
	.help_order = ARG_ORDER_AFTER(&benchmark),
};
