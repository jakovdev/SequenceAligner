#include "io/writer.h"

#ifdef _WIN32
#include <synchapi.h>
typedef CRITICAL_SECTION pthread_mutex_t;
#define pthread_mutex_init(m, _) InitializeCriticalSection(m)
#define pthread_mutex_lock(m) EnterCriticalSection(m)
#define pthread_mutex_unlock(m) LeaveCriticalSection(m)
#define pthread_mutex_destroy(m) DeleteCriticalSection(m)
#else
#include <pthread.h>
#endif

#include <args.h>
#include <hdf5.h>
#include <print.h>
#include <progress.h>
#include <stdatomic.h>
#include <string.h>
#include <strings.h>
#include <zlib.h>

#include "system/os.h"
#include "util/benchmark.h" /* TEMP */
#include "util/macros.h"

constexpr usz H5_MAX_CHUNK_SIZE = 4 * KiB;
constexpr usz H5_MIN_CHUNK_SIZE = 256;
constexpr usz H5_SLAB_TARGET = 512 * MiB;
constexpr usz TILE_J = 32;
constexpr usz TILE_I = 64;
unsigned COMPRESSION = 1;

static bool hdf5_ext(const char *path)
{
	static const char *EXTS[] = { "hdf5", "h5", nullptr };
	const char *name = file_name(path);
	const char *dot = strrchr(name, '.');
	if (dot && dot != name) {
		for (const char **ext = EXTS; *ext; ext++) {
			if (strcasecmp(*ext, dot + 1) == 0)
				return true;
		}
	}
	return print_Yn("Invalid file extension, default to hdf5?"); /* TEMP */
}

static void matrix_mirror(const s32 *restrict tri, s32 *restrict dst,
			  usz stride, usz r0, usz r1, usz c0, usz c1)
{
	for (usz i = r0; i < r1; i++) {
		s32 *row = dst + (i - r0) * stride;
		if (c0 < i) {
			usz hi = min(c1, i);
			memcpy(row, tri + pair_count(i) + c0,
			       byteof(row, hi - c0));
		}
		if (i >= c0 && i < c1)
			row[i - c0] = 0;
	}

	usz ilim = min(r1, c1 - 1);
	for (usz ib = r0; ib < ilim; ib += TILE_I) {
		usz ie = min(ib + TILE_I, r1);
		for (usz j = max(c0, ib + 1); j < c1; j++) {
			const s32 *src = tri + pair_count(j);
			usz imax = min(ie, j);
			s32 *out = dst + (ib - r0) * stride + (j - c0);
			for (usz i = ib; i < imax; i++, out += stride)
				*out = src[i];
		}
	}
}

struct convert {
	const s32 *tri;
	s32 *buf;
	usz dim;
	usz off;
	usz end;
	_Atomic usz next;
};

static void convert_worker(void *p)
{
	struct convert *c = p;
begin:
	usz t = atomic_fetch_add_explicit(&c->next, 1, memory_order_relaxed);
	usz j0 = t * TILE_J;
	if (j0 >= c->dim)
		return;
	matrix_mirror(c->tri, c->buf + j0, c->dim, c->off, c->end, j0,
		      min(j0 + TILE_J, c->dim));
	goto begin;
}

struct deflate {
	const s32 *tri;
	usz dim;
	usz chunk;
	usz side;
	hid_t dset;
	pthread_mutex_t lock;
	_Atomic usz next;
	_Atomic bool failed;
};

static void deflate_worker(void *p)
{
	struct deflate *d = p;
	usz chunk = d->chunk;
	usz elems = chunk * chunk;
	usz raw = elems * sizeof(s32);

	usz bound = compressBound(raw);
	s32 *tile = alloc_cl(raw);
	u8 *shuf = alloc_cl(raw);
	u8 *comp = alloc_cl(bound);
	if (!tile || !shuf || !comp) {
		atomic_store(&d->failed, true);
		goto done;
	}
next:
	if (atomic_load_explicit(&d->failed, memory_order_relaxed))
		goto done;
	usz t = atomic_fetch_add_explicit(&d->next, 1, memory_order_relaxed);
	if (t >= d->side * d->side)
		goto done;

	usz r0 = t / d->side * chunk;
	usz c0 = t % d->side * chunk;
	usz r1 = min(r0 + chunk, d->dim);
	usz c1 = min(c0 + chunk, d->dim);
	if (r1 - r0 < chunk || c1 - c0 < chunk)
		memset(tile, 0, raw);
	matrix_mirror(d->tri, tile, chunk, r0, r1, c0, c1);

	for (usz i = 0; i < elems; i++) {
		u32 v = (u32)tile[i];
		shuf[i] = (u8)v;
		shuf[i + elems] = (u8)(v >> 8);
		shuf[i + elems * 2] = (u8)(v >> 16);
		shuf[i + elems * 3] = (u8)(v >> 24);
	}

	usz sz = 0;
	z_stream z = {};
	int st = COMPRESSION == 1 ? Z_RLE : Z_DEFAULT_STRATEGY;
	if (deflateInit2(&z, COMPRESSION, Z_DEFLATED, MAX_WBITS, 8, st) != Z_OK)
		goto deflate_end;
	z.next_in = shuf;
	z.avail_in = (u32)raw;
	z.next_out = comp;
	z.avail_out = (u32)bound;
	sz = deflate(&z, Z_FINISH) == Z_STREAM_END ? z.total_out : 0;
	deflateEnd(&z);
deflate_end:
	bool ok = sz != 0;
	if (ok) {
		hsize_t of[2] = { r0, c0 };
		pthread_mutex_lock(&d->lock);
		ok = H5Dwrite_chunk(d->dset, H5P_DEFAULT, 0, of, sz, comp) >= 0;
		pthread_mutex_unlock(&d->lock);
	}
	if (!ok)
		atomic_store(&d->failed, true);
	else
		progress_add(1);
	goto next;
done:
	free_al(tile);
	free_al(shuf);
	free_al(comp);
}

static bool write_compressed(hid_t dset, const s32 *tri, usz dim, usz chunk)
{
	struct deflate d = {
		.tri = tri,
		.dim = dim,
		.chunk = chunk,
		.side = (dim + chunk - 1) / chunk,
		.dset = dset,
	};
	pthread_mutex_init(&d.lock, NULL);
	atomic_init(&d.next, 0);
	atomic_init(&d.failed, false);
	progress_start(d.side * d.side, THREAD_NUM, 250, "Compressing to HDF5");
	parallelize(deflate_worker, &d);
	bool success = !atomic_load(&d.failed);
	progress_end(success);
	pthread_mutex_destroy(&d.lock);
	if (!success)
		perr("Failed to compress or write HDF5 chunk");
	return success;
}

#define hids_create(name, ...)                      \
	enum hids_##name{ __VA_ARGS__, name##num }; \
	hid_t name[name##num] = { [0 ... name##num - 1] = H5I_INVALID_HID }

#define hids_free(hid_close, name)                                      \
	for (enum hids_##name hids_i = 0; hids_i < name##num; ++hids_i) \
		if (name[hids_i] != H5I_INVALID_HID)                    \
	hid_close(name[hids_i])

static bool write_contiguous(hid_t dset, const s32 *tri, usz dim)
{
	bool success = false;
	hids_create(s, fspc, mspc);
	s32 *buf = nullptr;

	usz available = memory_cpu();
	if (!available) {
		perr("Failed to retrieve available memory");
		return false;
	}

	usz row_bytes = dim * sizeof(*buf);
	usz slab_bytes = min(available / 4, H5_SLAB_TARGET);
	usz slab = min(max(slab_bytes / row_bytes, 1), dim);
	buf = alloc_mmap(row_bytes * slab, false);
	if (!buf) {
		perr("Out of memory during HDF5 conversion");
		return false;
	}

	s[fspc] = H5Dget_space(dset);
	if (s[fspc] < 0) {
		perr("Failed to get HDF5 dataspace for Similarity Matrix");
		goto cleanup;
	}

	progress_start(dim, 1, 250, "Converting to HDF5");
	struct convert cv = { .tri = tri, .buf = buf, .dim = dim };
	for (usz off = 0; off < dim; off += slab) {
		usz end = min(off + slab, dim);
		usz rows = end - off;

		cv.off = off;
		cv.end = end;
		atomic_init(&cv.next, 0);
		parallelize(convert_worker, &cv);

		hsize_t start[2] = { off, 0 };
		hsize_t count[2] = { rows, dim };
		H5Sselect_hyperslab(s[fspc], H5S_SELECT_SET, start, NULL, count,
				    NULL);
		s[mspc] = H5Screate_simple(2, count, NULL);
		if (s[mspc] < 0 || H5Dwrite(dset, H5T_NATIVE_INT32, s[mspc],
					    s[fspc], H5P_DEFAULT, buf) < 0) {
			perr("Failed to write matrix slab to HDF5");
			goto progress;
		}
		H5Sclose(s[mspc]);
		s[mspc] = H5I_INVALID_HID;
		progress_add(rows);
	}
	success = true;
progress:
	progress_end(success);
cleanup:
	hids_free(H5Sclose, s);
	free_mmap(buf);
	return success;
}

static enum writer_result write_hdf5(struct output out, struct input in,
				     const char *path)
{
	pverbm("Trying out HDF5 writer");
	if (!hdf5_ext(path))
		return WRITER_UNSUPPORTED;
	pverbl("Using HDF5 writer");
	bench_output_start(); /* TEMP */

	enum writer_result res = WRITER_ERROR;
	hids_create(f, floc);
	hids_create(t, tstr);
	hids_create(d, dseq, dmat);
	hids_create(s, sseq, smat);
	const char **sd = nullptr;

	hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
	H5Pset_libver_bounds(fapl, H5F_LIBVER_LATEST, H5F_LIBVER_LATEST);
	H5Pset_alignment(fapl, H5_MAX_CHUNK_SIZE, H5_MAX_CHUNK_SIZE);
	f[floc] = H5Fcreate(path, H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
	H5Pclose(fapl);
	if (f[floc] < 0) {
		perr("Failed to create HDF5 file: %s", file_name(path));
		return WRITER_ERROR;
	}

	usz dim = in.num;
	pinfo("Writing %zu sequences to HDF5", dim);

	hsize_t seq_dims[1] = { dim };
	s[sseq] = H5Screate_simple(1, seq_dims, NULL);
	if (s[sseq] < 0) {
		perr("Failed to create HDF5 dataspace for sequences");
		goto cleanup;
	}

	t[tstr] = H5Tcopy(H5T_C_S1);
	H5Tset_size(t[tstr], H5T_VARIABLE);
	d[dseq] = H5Dcreate2(f[floc], "/sequences", t[tstr], s[sseq],
			     H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
	if (d[dseq] < 0) {
		perr("Failed to create HDF5 dataset for sequences");
		goto cleanup;
	}

	sd = malloc(byteof(sd, dim));
	if (!sd) {
		perr("Out of memory allocating HDF5 sequence data");
		goto cleanup;
	}
	for (u32 i = 0; i < in.num; i++)
		sd[i] = (const char *)(in.seqs + in.meta[i].off);

	if (H5Dwrite(d[dseq], t[tstr], H5S_ALL, H5S_ALL, H5P_DEFAULT, sd) < 0) {
		perr("Failed to write sequence data to HDF5 dataset");
		goto cleanup;
	}

	hsize_t matrix_dims[2] = { dim, dim };
	s[smat] = H5Screate_simple(2, matrix_dims, NULL);
	if (s[smat] < 0) {
		perr("Failed to create HDF5 dataspace for Similarity Matrix");
		goto cleanup;
	}

	hid_t plist_id = H5Pcreate(H5P_DATASET_CREATE);
	H5Pset_fill_time(plist_id, H5D_FILL_TIME_NEVER);
	usz chunk = 0;
	if (COMPRESSION && dim > H5_MIN_CHUNK_SIZE) {
		usz target = (2 * MiB) / (1 + COMPRESSION / 3);
		chunk = 64;
		while (chunk * 2 <= dim &&
		       chunk * 2 * chunk * 2 * sizeof(*out.matrix) <= target)
			chunk *= 2;
		chunk = max(chunk, H5_MIN_CHUNK_SIZE);
		chunk = min(chunk, H5_MAX_CHUNK_SIZE);
		chunk = min(chunk, dim);
		hsize_t chunk_dims[2] = { chunk, chunk };
		H5Pset_chunk(plist_id, 2, chunk_dims);
		H5Pset_shuffle(plist_id);
		H5Pset_deflate(plist_id, COMPRESSION);
		pverb("HDF5 chunk size: %zu x %zu", chunk, chunk);
	}
	d[dmat] = H5Dcreate2(f[floc], "/similarity_matrix", H5T_STD_I32LE,
			     s[smat], H5P_DEFAULT, plist_id, H5P_DEFAULT);
	H5Pclose(plist_id);
	if (d[dmat] < 0) {
		perr("Failed to create HDF5 dataset for Similarity Matrix");
		goto cleanup;
	}

	if (!(chunk ? write_compressed(d[dmat], out.matrix, dim, chunk) :
		      write_contiguous(d[dmat], out.matrix, dim)))
		goto cleanup;

	pverb("HDF5 writing finished successfuly");
	res = WRITER_SUCCESS;
cleanup:
	free(sd);
	hids_free(H5Sclose, s);
	hids_free(H5Dclose, d);
	hids_free(H5Tclose, t);
	hids_free(H5Fclose, f);
	return res;
}
WRITER_REGISTER(hdf5, write_hdf5);

ARG_PARSE_UL(parse_compression, 10, unsigned, (unsigned), val <= 9,
	     "Compression level must be between 0-9")

ARGS_EXTERN(filter_threshold, output_path, disable_write);

static void print_compression(void)
{
	if (!*disable_write.set)
		pinfom("Compression: %u", COMPRESSION);
}

ARGUMENT(compression) = {
	.opt = 'z',
	.lopt = "compression",
	.help = "Compression level for HDF5 datasets [0-9]\n  Default: 1",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.dest = &COMPRESSION,
	.parse_callback = parse_compression,
	.action_callback = print_compression,
	.action_order = ARG_ORDER_AFTER(&filter_threshold),
	.help_order = ARG_ORDER_AFTER(&filter_threshold),
	ARG_DEPENDS(&output_path),
};

#ifdef MINGW_LIBSZ
int SZ_BufftoBuffCompress(void *, usz *, const void *, usz, void *);
int SZ_BufftoBuffDecompress(void *, usz *, const void *, usz, void *);
int SZ_encoder_enabled(void);
void *__imp_SZ_BufftoBuffCompress = (void *)SZ_BufftoBuffCompress;
void *__imp_SZ_BufftoBuffDecompress = (void *)SZ_BufftoBuffDecompress;
void *__imp_SZ_encoder_enabled = (void *)SZ_encoder_enabled;
#endif
