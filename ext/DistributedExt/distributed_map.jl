# Batches come from a channel so a run of expensive paths does not hold up the others;
# results are stored by index, so the output is independent of batch arrival order.

transport_workers()::Vector{Int} = Distributed.workers()
transport_myid()::Int = Distributed.myid()
transport_channel(::Type{T}, n::Int) where {T} =
    Distributed.RemoteChannel(() -> Channel{T}(n))
transport_run(f, pid::Int, args...) = Distributed.remotecall_wait(f, pid, args...)
transport_query(f, pid::Int, args...) = Distributed.remotecall_fetch(f, pid, args...)

# An empty range tells a process it is done; one is queued per process. A sentinel
# keeps termination independent of how the transport reports a closed channel.
const STOP_TOKEN = 1:0

# `workers()` reports the driver itself when no worker process was started, which
# would run the whole solve here.
function HCN.worker_ids(exec::HCN.DistributedExecutor)::Vector{Int}
    isempty(exec.worker_ids) || return exec.worker_ids
    pids = transport_workers()
    (length(pids) == 1 && only(pids) == transport_myid()) && throw(
        ArgumentError(
            "`DistributedExecutor` found no processes to track on. Start some " *
                "with `Distributed.addprocs(n)`, or name them with `worker_ids`.",
        ),
    )
    return pids
end

function check_pids(pids::Vector{Int})::Nothing
    id = Base.PkgId(HCN)
    me = transport_myid()
    for pid in pids
        pid == me && continue
        transport_query(Base.root_module_exists, pid, id) || throw(
            ArgumentError(
                "process $pid does not have HomotopyContinuation loaded. Run " *
                    "`@everywhere using HomotopyContinuation` before solving " *
                    "with `DistributedExecutor`.",
            ),
        )
    end
    return nothing
end

# A process's thread count is known only there, so it is asked once.
task_counts(exec::HCN.DistributedExecutor, pids::Vector{Int})::Vector{Int} =
    [min(HCN.ntasks(exec), transport_query(Threads.nthreads, pid)) for pid in pids]

# Enough batches per process that a run of expensive paths cannot hold up the
# solve, but never fewer paths than a process has tasks.
function batch_length(exec::HCN.DistributedExecutor, n::Int, ntasks::Vector{Int})::Int
    nprocs = length(ntasks)
    return min(HCN.batch_size(exec), max(cld(n, 8 * nprocs), min(maximum(ntasks), cld(n, nprocs))))
end

# `@sync` wraps a worker failure in nested task/capture layers; report the error
# the user's system actually threw.
function root_cause(e)
    e isa TaskFailedException && return root_cause(e.task.exception)
    e isa CompositeException &&
        !isempty(e.exceptions) && return root_cause(e.exceptions[1])
    e isa Distributed.RemoteException && return root_cause(e.captured)
    e isa CapturedException && return root_cause(e.ex)
    return e
end

# Only this task touches the channels. A stop is checked before each take, so a taken
# batch is always tracked; a failing batch still sends the results below the failure.
function run_batches(
        work::W,
        jobs::Distributed.RemoteChannel{Channel{UnitRange{Int}}},
        out::Distributed.RemoteChannel{Channel{Tuple{UnitRange{Int}, Vector{R}}}},
        ntasks::Int,
        stopflag::Distributed.RemoteChannel{Channel{Bool}},
    )::Nothing where {R, W <: HCN.PathWork{R}}
    isready(stopflag) && return nothing
    batch = take!(jobs)
    isempty(batch) && return nothing
    pool = HCN.WorkerPool(work)
    while !isempty(batch)
        rs = try
            HCN.map_paths(ntasks, pool, work, batch)
        catch
            below = results_below_failure(pool, work, batch)
            isempty(below) || put!(out, (first(batch):(first(batch) + length(below) - 1), below))
            rethrow()
        end
        put!(out, (batch, rs))
        isready(stopflag) && break
        batch = take!(jobs)
    end
    return nothing
end

# Paths are deterministic, so tracking the batch again in order stops at its
# smallest failing position.
function results_below_failure(
        pool::HCN.WorkerPool, work::W, batch::UnitRange{Int},
    )::Vector{R} where {R, W <: HCN.PathWork{R}}
    below = R[]
    try
        for i in batch
            push!(below, only(HCN.map_paths(1, pool, work, i:i)))
        end
    catch
    end
    return below
end

# The stop is applied on the driver, so a user callback never crosses to a worker;
# batches are taken in increasing order, so the driver waits for exactly those below it.
function HCN.map_paths(
        exec::HCN.DistributedExecutor, ::HCN.WorkerPool, work::W, idxs::UnitRange{Int},
        report::P, stop::S,
    ) where {R, W <: HCN.PathWork{R}, P, S}
    n = length(idxs)
    results = Vector{R}(undef, n)
    n == 0 && return results

    pids = HCN.worker_ids(exec)
    check_pids(pids)
    ntasks = task_counts(exec, pids)
    bs = batch_length(exec, n, ntasks)
    n_batches = cld(n, bs)
    # Receiving a work unit rebuilds the system's evaluator, so a process that
    # could only draw a stop token is left out.
    if n_batches < length(pids)
        pids = pids[1:n_batches]
        ntasks = ntasks[1:n_batches]
    end

    jobs = transport_channel(UnitRange{Int}, n_batches + length(pids))
    out = transport_channel(Tuple{UnitRange{Int}, Vector{R}}, n_batches)
    # One slot for the driver and one per process, so no `put!` can block.
    stopflag = transport_channel(Bool, 1 + length(pids))
    stop_at = n + 1
    try
        for j in 1:n_batches
            put!(jobs, idxs[((j - 1) * bs + 1):min(j * bs, n)])
        end
        for _ in pids
            put!(jobs, STOP_TOKEN)
        end

        tracking = @async begin
            try
                @sync for (k, pid) in enumerate(pids)
                    @async try
                        transport_run(run_batches, pid, work, jobs, out, ntasks[k], stopflag)
                    catch
                        # The other processes take no further batch.
                        put!(stopflag, true)
                        rethrow()
                    end
                end
            finally
                # Finished or failed, unblock the collector below.
                close(out)
            end
        end

        received = falses(n_batches)
        prefix = 0
        need = n_batches
        try
            while prefix < need
                batch, rs = take!(out)
                first_k = first(batch) - first(idxs) + 1
                copyto!(results, first_k, rs, 1, length(rs))
                for (m, r) in enumerate(rs)
                    k = first_k + m - 1
                    k < stop_at || break
                    if HCN.stops_after(stop, r)
                        stop_at = k
                        need = fld1(k, bs)
                        isready(stopflag) || put!(stopflag, true)
                    end
                end
                # A batch cut short by a failure counts only if the stop is in it.
                last_k = min(first_k + bs - 1, n)
                received[fld1(first_k, bs)] =
                    first_k + length(rs) - 1 >= min(last_k, stop_at)
                # Reported in position order once every batch below has arrived,
                # so a path above the final stop is never reported.
                while prefix < n_batches && received[prefix + 1]
                    prefix += 1
                    for k in ((prefix - 1) * bs + 1):min(prefix * bs, n, stop_at)
                        report(idxs[k], results[k])
                    end
                end
            end
        catch e
            e isa InvalidStateException || rethrow()
        end

        # A failure in a needed batch is surfaced rather than the gap; one above the stop
        # position is one the inline loop never reaches.
        try
            wait(tracking)
        catch e
            prefix >= need || throw(root_cause(e))
        end
        prefix >= need || error(
            "distributed tracking returned $prefix of $need batches",
        )
    finally
        # A stop or a failure leaves batches queued; drop them instead of waiting
        # for the finalizer.
        close(jobs)
    end
    return resize!(results, min(stop_at, n))
end
