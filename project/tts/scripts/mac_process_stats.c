/* Same public Mach memory counters as PerformanceStats.swift, for Python baselines. */
#include <mach/mach.h>
#include <stdint.h>
int voicelab_memory(uint64_t *footprint, uint64_t *resident) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t status = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count);
    if (status != KERN_SUCCESS) return status;
    *footprint = info.phys_footprint;
    *resident = info.resident_size;
    return 0;
}
