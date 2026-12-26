#include "io/writer.h"

#include <args.h>
#include <hdf5.h>
#include <print.h>
#include <stdatomic.h>
#include <string.h>
#include <strings.h>

#include "bio/method.h"
#include "system/os.h"
#include "util/benchmark.h" /* TEMP */
#include "util/macros.h"

constexpr usz H5_MAX_CHUNK_SIZE = 4 * KiB;
constexpr usz H5_MIN_CHUNK_SIZE = 256;
constexpr usz H5_SLAB_TARGET = 512 * MiB;
constexpr usz TILE_J = 32;
constexpr usz TILE_I = 64;
unsigned COMPRESSION;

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

struct convert {
	const shz *tri;
	shz *buf;
	usz dim;
	usz off;
	usz end;
	_Atomic usz next;
};

static void convert_worker(void *p)
{
	struct convert *c = p;
	const shz *restrict tri = c->tri;
	shz *restrict buf = c->buf;
	usz dim = c->dim, off = c->off, end = c->end;
	usz tiles = (dim + TILE_J - 1) / TILE_J;
begin:
	usz t = atomic_fetch_add_explicit(&c->next, 1, memory_order_relaxed);
	if (t >= tiles)
		return;
	usz j0 = t * TILE_J;
	usz j1 = min(j0 + TILE_J, dim);
	for (usz i = off; i < end; i++) {
		shz *row = buf + (i - off) * dim;
		if (j0 < i) {
			usz hi = min(j1, i);
			memcpy(row + j0, tri + alignments(i) + j0,
			       byteof(row, hi - j0));
		}
		if (i >= j0 && i < j1)
			row[i] = 0;
	}

	usz ilim = min(end, j1 - 1);
	for (usz ib = off; ib < ilim; ib += TILE_I) {
		usz ie = min(ib + TILE_I, end);
		for (usz j = max(j0, ib + 1); j < j1; j++) {
			const shz *src = tri + alignments(j);
			usz imax = min(ie, j);
			shz *dst = buf + (ib - off) * dim + j;
			for (usz i = ib; i < imax; i++, dst += dim)
				*dst = src[i];
		}
	}
	goto begin;
}

#define hids_create(name, ...)                      \
	enum hids_##name{ __VA_ARGS__, name##num }; \
	hid_t name[name##num] = { [0 ... name##num - 1] = H5I_INVALID_HID }

#define hids_free(hid_close, name)                                      \
	for (enum hids_##name hids_i = 0; hids_i < name##num; ++hids_i) \
		if (name[hids_i] != H5I_INVALID_HID)                    \
	hid_close(name[hids_i])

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
	hids_create(s, sloc, sseq, smem, smat);
	const char **sd = nullptr;
	shz *buf = nullptr;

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
	s[sseq] = H5Screate_simple(1, seq_dims, nullptr);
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
	for (uhz i = 0; i < in.num; i++)
		sd[i] = (const char *)(in.seqs + in.meta[i].off);

	if (H5Dwrite(d[dseq], t[tstr], H5S_ALL, H5S_ALL, H5P_DEFAULT, sd) < 0) {
		perr("Failed to write sequence data to HDF5 dataset");
		goto cleanup;
	}

	hsize_t matrix_dims[2] = { dim, dim };
	s[smat] = H5Screate_simple(2, matrix_dims, nullptr);
	if (s[smat] < 0) {
		perr("Failed to create HDF5 dataspace for Similarity Matrix");
		goto cleanup;
	}

	hid_t plist_id = H5Pcreate(H5P_DATASET_CREATE);
	H5Pset_fill_time(plist_id, H5D_FILL_TIME_NEVER);
	usz chunk_dim = 0;
	if (COMPRESSION && dim > H5_MIN_CHUNK_SIZE) {
		usz target = (2 * MiB) / (1 + COMPRESSION / 3);
		chunk_dim = 64;
		while (chunk_dim * 2 <= dim &&
		       chunk_dim * 2 * chunk_dim * 2 * sizeof(*buf) <= target)
			chunk_dim *= 2;
		chunk_dim = max(chunk_dim, H5_MIN_CHUNK_SIZE);
		chunk_dim = min(chunk_dim, H5_MAX_CHUNK_SIZE);
		chunk_dim = min(chunk_dim, dim);
		hsize_t chunk_dims[2] = { chunk_dim, chunk_dim };
		H5Pset_chunk(plist_id, 2, chunk_dims);
		H5Pset_shuffle(plist_id);
		H5Pset_deflate(plist_id, COMPRESSION);
		pverb("HDF5 chunk size: %zu x %zu", chunk_dim, chunk_dim);
	}
	d[dmat] = H5Dcreate2(f[floc], "/similarity_matrix", H5T_STD_I32LE,
			     s[smat], H5P_DEFAULT, plist_id, H5P_DEFAULT);
	H5Pclose(plist_id);
	if (d[dmat] < 0) {
		perr("Failed to create HDF5 dataset for Similarity Matrix");
		goto cleanup;
	}

	usz available = memory_cpu();
	if (!available) {
		perr("Failed to retrieve available memory");
		goto cleanup;
	}

	usz row_bytes = byteof(buf, dim);
	usz slab_bytes = min(available / 4, H5_SLAB_TARGET);
	usz slab = max(slab_bytes / row_bytes, 1);
	if (chunk_dim)
		slab = max(slab / chunk_dim, 1) * chunk_dim;
	slab = min(slab, dim);
	buf = alloc_mmap(row_bytes * slab, false);
	if (!buf) {
		perr("Out of memory during HDF5 conversion");
		goto cleanup;
	}

	s[sloc] = H5Dget_space(d[dmat]);
	if (s[sloc] < 0) {
		perr("Failed to get HDF5 dataspace for Similarity Matrix");
		goto cleanup;
	}

	ppercent(0, "Converting to HDF5");
	struct convert cv = { .tri = out.matrix, .buf = buf, .dim = dim };
	for (usz off = 0; off < dim; off += slab) {
		usz end = min(off + slab, dim);
		usz rows = end - off;

		cv.off = off;
		cv.end = end;
		atomic_init(&cv.next, 0);
		parallelize(convert_worker, &cv);

		hsize_t start[2] = { off, 0 };
		hsize_t count[2] = { rows, dim };
		H5Sselect_hyperslab(s[sloc], H5S_SELECT_SET, start, nullptr,
				    count, nullptr);
		hsize_t mem_dims[2] = { rows, dim };
		s[smem] = H5Screate_simple(2, mem_dims, nullptr);
		if (s[smem] < 0) {
			perr("Failed to create memory dataspace for matrix chunk");
			goto cleanup;
		}
		if (H5Dwrite(d[dmat], H5T_NATIVE_INT32, s[smem], s[sloc],
			     H5P_DEFAULT, buf) < 0) {
			perr("Failed to write chunk to HDF5");
			goto cleanup;
		}
		pproport(end, dim, "Converting to HDF5");
	}
	ppercent(100, "Converting to HDF5");
	pverb("HDF5 writing finished successfuly");
	res = WRITER_SUCCESS;
cleanup:
	free_mmap(buf);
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

static void print_compression(void)
{
	pinfom("Compression: %u", COMPRESSION);
}

ARGS_EXTERN(filter_threshold, output_path);

ARGUMENT(compression) = {
	.opt = 'z',
	.lopt = "compression",
	.help = "Compression level for HDF5 datasets [0-9]",
	.param = "N",
	.param_req = ARG_PARAM_REQUIRED,
	.dest = &COMPRESSION,
	.parse_callback = parse_compression,
	.action_callback = print_compression,
	.action_phase = ARG_CALLBACK_IF_SET,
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
