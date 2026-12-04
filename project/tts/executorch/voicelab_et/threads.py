"""Configure the process-global ExecuTorch pool before loading any programs."""
_configured = None


def configure(threads):
    global _configured
    import torch
    from executorch.extension.pybindings import portable_lib
    if threads < 1:
        raise ValueError("threads must be positive")
    if _configured is None:
        # This CLI owns the process; no program has been loaded at this point.
        portable_lib._unsafe_reset_threadpool(threads)
        _configured = threads
    elif _configured != threads:
        raise ValueError("Cannot change ExecuTorch pool size after programs may have been loaded")
    torch.set_num_threads(threads)
    return portable_lib._threadpool_get_thread_count()
