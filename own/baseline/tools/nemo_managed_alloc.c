/* PyTorch CUDAPluggableAllocator for the Nemotron card runs on a 16 GB GPU (tools/nemo_managed.py builds and installs it).
 *
 * Blocks of at least NM_THRESHOLD bytes come from CUDA unified memory (cudaMallocManaged), which the driver may page out to
 * host memory when the GPU is oversubscribed. Smaller blocks come from the device's stream-ordered pool (cudaMallocAsync).
 * Only where the bytes live changes: every kernel, shape, stride and alignment (at least 256 bytes either way) stays the same.
 * nm_stats(out[10]) reports current and peak bytes per kind and the number of calls, which proves the allocator is in use.
 */
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

/* The CUDA runtime declarations this file needs, as in cuda_runtime_api.h and driver_types.h of CUDA 12.9 and 13.2 (the pip
 * packages ship those headers without crt/host_defines.h, so they cannot be included). Linked against the stack's libcudart. */
typedef int cudaError_t;
typedef struct CUstream_st *cudaStream_t;
typedef struct CUmemPoolHandle_st *cudaMemPool_t;
enum cudaMemPoolAttr { cudaMemPoolAttrReleaseThreshold = 0x4 };
#define cudaSuccess 0
#define cudaMemAttachGlobal 0x01
cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags);
cudaError_t cudaMallocAsync(void **devPtr, size_t size, cudaStream_t hStream);
cudaError_t cudaFreeAsync(void *devPtr, cudaStream_t hStream);
cudaError_t cudaFree(void *devPtr);
cudaError_t cudaGetLastError(void);
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *memPool, int device);
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void *value);

#define NM_THRESHOLD ((size_t)256 << 20)

static size_t current_pool, peak_pool, current_managed, peak_managed, peak_total, managed_blocks, failures, malloc_calls, free_calls, pool_blocks;
static int pool_configured = -1;

static void raise_peak(size_t *peak, size_t value) {
    size_t old = __atomic_load_n(peak, __ATOMIC_RELAXED);
    while (value > old && !__atomic_compare_exchange_n(peak, &old, value, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

void *nm_malloc(ssize_t size, int device, cudaStream_t stream) {
    void *ptr = NULL;
    __atomic_add_fetch(&malloc_calls, 1, __ATOMIC_RELAXED);  /* proof that PyTorch really allocates through this file */
    if (__atomic_exchange_n(&pool_configured, device, __ATOMIC_RELAXED) != device) {
        cudaMemPool_t pool;  /* keep freed pool memory for reuse instead of returning it at every synchronization */
        uint64_t keep = UINT64_MAX;
        if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess)
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
    }
    if ((size_t)size >= NM_THRESHOLD) {
        if (cudaMallocManaged(&ptr, (size_t)size, cudaMemAttachGlobal) != cudaSuccess) {
            __atomic_add_fetch(&failures, 1, __ATOMIC_RELAXED);
            cudaGetLastError();
            return NULL;
        }
        __atomic_add_fetch(&managed_blocks, 1, __ATOMIC_RELAXED);
        raise_peak(&peak_managed, __atomic_add_fetch(&current_managed, (size_t)size, __ATOMIC_RELAXED));
    } else {
        if (cudaMallocAsync(&ptr, (size_t)size, stream) != cudaSuccess) {
            __atomic_add_fetch(&failures, 1, __ATOMIC_RELAXED);
            cudaGetLastError();
            return NULL;
        }
        __atomic_add_fetch(&pool_blocks, 1, __ATOMIC_RELAXED);
        raise_peak(&peak_pool, __atomic_add_fetch(&current_pool, (size_t)size, __ATOMIC_RELAXED));
    }
    raise_peak(&peak_total, __atomic_load_n(&current_pool, __ATOMIC_RELAXED) + __atomic_load_n(&current_managed, __ATOMIC_RELAXED));
    return ptr;
}

void nm_free(void *ptr, ssize_t size, int device, cudaStream_t stream) {
    (void)device;
    __atomic_add_fetch(&free_calls, 1, __ATOMIC_RELAXED);
    if ((size_t)size >= NM_THRESHOLD) {
        cudaFree(ptr);  /* synchronizes the device, so no queued kernel still reads the block */
        __atomic_sub_fetch(&current_managed, (size_t)size, __ATOMIC_RELAXED);
    } else {
        cudaFreeAsync(ptr, stream);  /* ordered after the work already queued on the block's stream */
        __atomic_sub_fetch(&current_pool, (size_t)size, __ATOMIC_RELAXED);
    }
}

void nm_stats(size_t *out) {
    out[0] = __atomic_load_n(&current_pool, __ATOMIC_RELAXED);
    out[1] = __atomic_load_n(&peak_pool, __ATOMIC_RELAXED);
    out[2] = __atomic_load_n(&current_managed, __ATOMIC_RELAXED);
    out[3] = __atomic_load_n(&peak_managed, __ATOMIC_RELAXED);
    out[4] = __atomic_load_n(&peak_total, __ATOMIC_RELAXED);
    out[5] = __atomic_load_n(&managed_blocks, __ATOMIC_RELAXED);
    out[6] = __atomic_load_n(&failures, __ATOMIC_RELAXED);
    out[7] = __atomic_load_n(&malloc_calls, __ATOMIC_RELAXED);
    out[8] = __atomic_load_n(&free_calls, __ATOMIC_RELAXED);
    out[9] = __atomic_load_n(&pool_blocks, __ATOMIC_RELAXED);
}

void nm_reset_peaks(void) {
    __atomic_store_n(&peak_pool, __atomic_load_n(&current_pool, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
    __atomic_store_n(&peak_managed, __atomic_load_n(&current_managed, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
    __atomic_store_n(&peak_total, __atomic_load_n(&current_pool, __ATOMIC_RELAXED) + __atomic_load_n(&current_managed, __ATOMIC_RELAXED),
                     __ATOMIC_RELAXED);
}
