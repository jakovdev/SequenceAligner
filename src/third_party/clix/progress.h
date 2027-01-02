/* SPDX-License-Identifier: MIT */
/* author: Jakov Dragičević (github:jakovdev)
 * copyright: MIT License
 *
 * Supports both Windows, common POSIX systems and ANSI C/C++ with extensions.
 * If you get declaration errors on POSIX systems define _POSIX_C_SOURCE
 * to >= @c 199309L before including anything in the implementer source file.
 * Documentation ends at `End of documentation`.
 *
 * Limitations:
 * - Only one progress monitor can be active at a time.
 * - Only prints whole/integer percentage points (0%, 1%, ... 99%, 100%).
 *
 * Quick Start:
 * 1. Before parallel region in main thread call progress_start()
 * 2. Inside parallel region in the outer-most loop call progress_add()
 * 3. After parallel region in main thread call progress_end()
 *
 * You can also use this for non-CPU/non-parallel workloads:
 * 1. Call progress_start() with threads = 1
 * 2. Call progress_add() with actual amount of work done out of total
 * 3. Call progress_end() when done.
 *
 * Example:

progress_start(rows * cols, num_threads, "Processing matrix");
double time_begin = current_time();
#pragma omp parallel
{
    #pragma omp for
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            process_matrix_cell(i, j);
        }
        progress_add(cols); // outer-most to minimize progress_add() calls
    }
}
double time_end = current_time(); // Do not include progress_end() time
progress_end(true); // prints "\rProcessing matrix 100%" by default
printf("Matrix processing time: %.2f", time_end - time_begin);

 * GPU example:

progress_start(total, 1, "Kernel progress");
while (start < total)
{
    size_t batch = start + BATCH_SIZE > total ? total - start : BATCH_SIZE;
    gpu_kernel_batch(start, batch, kernel, args);
    gpu_kernel_wait();
    progress_add(batch);
    start += batch;
}
progress_end(true);

 */

#ifndef PROGRESS_H_
#define PROGRESS_H_

#ifndef PROGRESS_EXTENSION
#define PROGRESS_UNDEF_PROGRESS_EXTENSION
#if defined(__GNUC__) || defined(__clang__)
#define PROGRESS_EXTENSION __extension__
#else
#define PROGRESS_EXTENSION
#endif
#endif
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)
PROGRESS_EXTENSION typedef unsigned __int64 p_count_t;
#else
PROGRESS_EXTENSION typedef unsigned long long int p_count_t;
#endif
#if (defined(__STDC_VERSION__) && __STDC_VERSION__ > 201710L) || \
	defined(__cplusplus)
typedef bool p_bool_t;
#else
PROGRESS_EXTENSION typedef _Bool p_bool_t;
#endif

/* Creates a background thread that updates the progress bar every "ms" ms.
 * Must be called from the main thread before starting parallel work.
 * Total is divided by threads to limit updates sent by each thread.
 * Returns false if thread creation fails or already running. */
p_bool_t progress_start(p_count_t total, int threads, int ms, const char *msg);

/* Must be called with thread-local work units completed out of total.
 * Does not guarantee immediate update if amount too small.
 * Recommended to call in the outer-most loop with highest amount possible. */
void progress_add(p_count_t amount);

/* Must be called from the main thread after all parallel work completes before
 * starting another progress monitor. Cleans up threads and heap. Passing false
 * will skip clamping progress to 100%. */
void progress_end(p_bool_t success);

/* Declares progress_disable, set it to true to disable progress bars */
#define PROGRESS_EXTERN_DISABLE extern p_bool_t progress_disable

#endif /* PROGRESS_H_ */
#if defined(PROGRESS_IMPLEMENTATION) && !defined(_PROGRESS_IMPLEMENTED)
#define _PROGRESS_IMPLEMENTED

p_bool_t progress_disable;

#ifndef PROGRESS_PRINT_H
#define PROGRESS_PRINT_H 0
#include <stdio.h>
#else
#ifndef PRINT_H_
/* Example:
#include "print.h"
#define PROGRESS_PRINT_H
#define PROGRESS_IMPLEMENTATION
#include "progress.h"
*/
#error "Include print.h before including progress.h"
#endif /* PRINT_H_ */
#undef PROGRESS_PRINT_H
#define PROGRESS_PRINT_H 1
#endif /* PROGRESS_PRINT_H */

#ifndef progress_bar
#if !PROGRESS_PRINT_H
/* Overridable before including progress.h. */
#define progress_bar(pct, msg)         \
	printf("\r%s %d%%", msg, pct); \
	fflush(stdout);
#endif /* progress_bar is a function in print.h */
#endif /* progress_bar */

#ifndef PROGRESS_MESSAGE_SIZE
/* Overridable before including progress.h. */
#define PROGRESS_MESSAGE_SIZE (64)
#endif /* PROGRESS_MESSAGE_SIZE */

/* End of documentation */

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ > 201710L) || \
	defined(__cplusplus)
#define P_TRUE true
#define P_FALSE false
#else
#define P_TRUE 1
#define P_FALSE 0
#endif

#ifdef _MSC_VER
#define P_THREAD_LOCAL __declspec(thread)
#define P_ALIGNAS(a) __declspec(align(a))
#else
#define P_THREAD_LOCAL __thread
#define P_ALIGNAS(a) __attribute__((aligned(a)))
#endif

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#define PROGRESS_UNDEF_WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#ifdef PROGRESS_UNDEF_WIN32_LEAN_AND_MEAN
#undef WIN32_LEAN_AND_MEAN
#undef PROGRESS_UNDEF_WIN32_LEAN_AND_MEAN
#endif

PROGRESS_EXTENSION typedef __int64 p_int64;

#define P_THREAD_T HANDLE
#define P_MONITOR_T unsigned __stdcall
#define P_CAST(x) ((volatile p_int64 *)(x))
#define P_ADD(ptr, val) _InterlockedExchangeAdd64(P_CAST(ptr), (p_int64)(val))
#define P_LOAD(ptr) _InterlockedExchangeAdd64(P_CAST(ptr), 0)
#define P_STORE(ptr, val) _InterlockedExchange64(P_CAST(ptr), (p_int64)(val))
#define P_CREATE(t, f) \
	(((t) = (HANDLE)_beginthreadex(NULL, 0, f, NULL, 0, NULL)) != NULL)
#define P_JOIN(t)                         \
	WaitForSingleObject(t, INFINITE); \
	CloseHandle(t);
#define P_SUCCESS 0

static HANDLE p_wait_event;
#define P_WAIT_INIT() (p_wait_event = CreateEvent(NULL, TRUE, FALSE, NULL))
#define P_WAIT_DESTROY() CloseHandle(p_wait_event)
#define P_WAIT_MS(ms) WaitForSingleObject(p_wait_event, (DWORD)(ms))
#define P_WAIT_SIGNAL() SetEvent(p_wait_event)
#define P_WAIT_RESET() ResetEvent(p_wait_event)
#define P_WAIT_TIME_INIT()

#else

#include <pthread.h>
#include <time.h>

#define P_THREAD_T pthread_t
#define P_MONITOR_T void *
#define P_CAST(x)
#define P_ADD(ptr, val) __atomic_fetch_add((ptr), (val), __ATOMIC_RELAXED)
#define P_LOAD(ptr) __atomic_load_n((ptr), __ATOMIC_ACQUIRE)
#define P_STORE(ptr, val) __atomic_store_n((ptr), (val), __ATOMIC_RELEASE)
#define P_CREATE(t, f) (pthread_create(&(t), NULL, (f), NULL) == 0)
#define P_JOIN(t) pthread_join((t), NULL)
#define P_SUCCESS NULL

static pthread_mutex_t p_mtx;
static pthread_cond_t p_cv;
#define P_WAIT_INIT() \
	(!pthread_mutex_init(&p_mtx, NULL) && !pthread_cond_init(&p_cv, NULL))
#define P_WAIT_DESTROY()               \
	pthread_mutex_destroy(&p_mtx); \
	pthread_cond_destroy(&p_cv)
#define P_WAIT_MS(ms)                                       \
	clock_gettime(CLOCK_REALTIME, &ts);                 \
	ts.tv_sec += (long)(ms) / 1000;                     \
	ts.tv_nsec += ((long)(ms) % 1000) * 1000000L;       \
	ts.tv_sec += ts.tv_nsec / 1000000000L;              \
	ts.tv_nsec %= 1000000000L;                          \
	pthread_mutex_lock(&p_mtx);                         \
	if (P_LOAD(&p_running))                             \
		pthread_cond_timedwait(&p_cv, &p_mtx, &ts); \
	pthread_mutex_unlock(&p_mtx)
#define P_WAIT_SIGNAL()             \
	pthread_mutex_lock(&p_mtx); \
	pthread_cond_signal(&p_cv); \
	pthread_mutex_unlock(&p_mtx)
#define P_WAIT_RESET()
#define P_WAIT_TIME_INIT() struct timespec ts;

#endif

#include <string.h>

static P_THREAD_LOCAL p_count_t t_done;
static P_THREAD_LOCAL p_count_t t_epoch;
static p_count_t p_epoch;

static P_ALIGNAS(64) p_count_t p_done;
static P_THREAD_T p_monitor_thrd;

static int p_ms;
static p_count_t p_total;
static p_count_t t_limit;
static char p_message[PROGRESS_MESSAGE_SIZE];

static P_ALIGNAS(64) volatile p_count_t p_running;

static int p_percent(p_count_t done)
{
	long double percentage;
	if (!p_total || !done)
		return 0;
	if (done >= p_total)
		return 100;
	percentage = ((long double)done * 100.0L) / (long double)p_total;
	return (int)percentage;
}

static P_MONITOR_T p_monitor(void *arg)
{
	P_WAIT_TIME_INIT()
	(void)arg;
	progress_bar(0, p_message);
	while (P_LOAD(&p_running)) {
		progress_bar(p_percent(P_LOAD(&p_done)), p_message);
		P_WAIT_MS(p_ms);
	}
	progress_bar(p_percent(P_LOAD(&p_done)), p_message);
	return P_SUCCESS;
}

p_bool_t progress_start(p_count_t total, int threads, int ms, const char *msg)
{
	if (progress_disable)
		return P_TRUE;
	if (P_LOAD(&p_running) || !msg || !total || threads < 1 || ms < 1 ||
	    !P_WAIT_INIT())
		return P_FALSE;

	strncpy(p_message, msg, sizeof(p_message));
	p_message[sizeof(p_message) - 1] = '\0';
	p_ms = ms;
	p_total = total;
	t_limit = total / ((p_count_t)threads * 100);
	if (!t_limit)
		t_limit = 1;

	++p_epoch;
	t_done = 0;
	t_epoch = p_epoch;

	P_WAIT_RESET();
	P_STORE(&p_done, 0);
	P_STORE(&p_running, 1);
	if (P_CREATE(p_monitor_thrd, p_monitor))
		return P_TRUE;

	P_STORE(&p_running, 0);
	P_WAIT_DESTROY();
	return P_FALSE;
}

static void progress_flush(void)
{
	if (t_done) {
		P_ADD(&p_done, t_done);
		t_done = 0;
	}
}

void progress_add(p_count_t a)
{
	if (progress_disable || !P_LOAD(&p_running))
		return;
	if (t_epoch != p_epoch) {
		t_epoch = p_epoch;
		t_done = 0;
	}
	if ((t_done += a) >= t_limit)
		progress_flush();
}

void progress_end(p_bool_t success)
{
	if (!progress_disable && P_LOAD(&p_running)) {
		progress_flush();
		if (success)
			P_STORE(&p_done, p_total);
		P_STORE(&p_running, 0);
		P_WAIT_SIGNAL();
		P_JOIN(p_monitor_thrd);
		P_WAIT_DESTROY();
	}
}

#undef P_TRUE
#undef P_FALSE
#undef P_THREAD_LOCAL
#undef P_ALIGNAS
#undef P_THREAD_T
#undef P_MONITOR_T
#undef P_CAST
#undef P_ADD
#undef P_LOAD
#undef P_STORE
#undef P_CREATE
#undef P_JOIN
#undef P_SUCCESS
#undef P_WAIT_INIT
#undef P_WAIT_DESTROY
#undef P_WAIT_MS
#undef P_WAIT_SIGNAL
#undef P_WAIT_RESET
#undef P_WAIT_TIME_INIT

#endif /* PROGRESS_IMPLEMENTATION */

#ifdef PROGRESS_UNDEF_PROGRESS_EXTENSION
#undef PROGRESS_EXTENSION
#undef PROGRESS_UNDEF_PROGRESS_EXTENSION
#endif

/*
progress.h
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
