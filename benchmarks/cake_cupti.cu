// Independent CUPTI Activity recorder for a single-process, single-stream experiment.
// An eviction kernel starts a sample. It is never included in the measured span.
#include <cuda_runtime.h>
#include <cupti.h>
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

struct Trace {
    uint64_t start, end;
    uint32_t stream, id;
    char name[192];
};
namespace {
std::mutex guard;
std::vector<Trace> rows;
int error = 0;
bool ready = false;

void CUPTIAPI allocate(uint8_t **dst, size_t *bytes, size_t *limit) {
    *bytes = 4 * 1024 * 1024;
    *limit = 0;
    *dst = static_cast<uint8_t *>(std::malloc(*bytes));
    if (!*dst) std::abort();
}
void CUPTIAPI receive(CUcontext ctx, uint32_t sid, uint8_t *data, size_t, size_t usable) {
    size_t dropped = 0;
    CUptiResult q = cuptiActivityGetNumDroppedRecords(ctx, sid, &dropped);
    std::lock_guard<std::mutex> lock(guard);
    if (q != CUPTI_SUCCESS || dropped) error = -101;
    CUpti_Activity *record = nullptr;
    while (usable) {
        CUptiResult r = cuptiActivityGetNextRecord(data, usable, &record);
        if (r == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (r != CUPTI_SUCCESS) { error = -102; break; }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto *k = reinterpret_cast<CUpti_ActivityKernel10 *>(record);
        if (!k->start || k->end <= k->start || !k->name) { error = -103; continue; }
        Trace row{k->start, k->end, k->streamId, k->correlationId, {}};
        std::strncpy(row.name, k->name, sizeof(row.name) - 1);
        rows.push_back(row);
    }
    std::free(data);
}
}
extern "C" __global__ void mc_evict_l2(uint4 *a, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint4 t = a[i];
        a[i] = make_uint4(t.x + 1u, t.y + 3u, t.z + 5u, t.w + 7u);
    }
}
extern "C" int mc_evict(void *p, unsigned bytes, cudaStream_t stream) {
    mc_evict_l2<<<4096,256,0,stream>>>(static_cast<uint4*>(p), bytes/16);
    return int(cudaGetLastError());
}
extern "C" int mc_start() {
    if (!ready) {
        int r = cuptiActivityRegisterCallbacks(allocate, receive);
        if (r) return r;
        ready = true;
    }
    return cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}
extern "C" int mc_stop() {
    return cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}
extern "C" int mc_read(Trace *out, int n) {
    int rc = cuptiActivityFlushAll(0);
    if (rc) return -1000 - rc;
    std::lock_guard<std::mutex> lock(guard);
    if (error) return error;
    int count = int(rows.size());
    if (out) {
        if (count > n) return -104;
        std::sort(rows.begin(), rows.end(), [](const Trace& x,const Trace& y){return x.start<y.start;});
        std::copy(rows.begin(), rows.end(), out);
    }
    rows.clear();
    return count;
}
extern "C" uint32_t mc_version() {
    uint32_t v = 0;
    return cuptiGetVersion(&v) == CUPTI_SUCCESS ? v : 0;
}
