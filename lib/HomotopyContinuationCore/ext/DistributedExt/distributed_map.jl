# Batches come from a channel so a run of expensive paths does not hold up the others;
# results are stored by index, so the output is independent of batch arrival order.

transport_workers()::Vector{Int} = Distributed.workers()
transport_myid()::Int = Distributed.myid()
function transport_channel(::Type{T}, n::Int)::Distributed.RemoteChannel{Channel{T}} where {T}
    return Distributed.RemoteChannel(() -> Channel{T}(n))
end
function transport_take!(ch::Distributed.RemoteChannel{Channel{T}})::T where {T}
    return take!(ch)::T
end
function transport_put!(ch::Distributed.RemoteChannel{Channel{T}}, v::T)::Nothing where {T}
    put!(ch, v)
    return nothing
end
transport_isready(ch::Distributed.RemoteChannel)::Bool = isready(ch)::Bool
function transport_close(ch::Distributed.RemoteChannel)::Nothing
    close(ch)
    return nothing
end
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

function required_pkg_ids(work)::Vector{Base.PkgId}
    ids = Base.PkgId[Base.PkgId(HCN)]
    for raw_m in (parentmodule(typeof(work)), work isa HCN.TrackingPlan ? parentmodule(typeof(work.route)) : HCN)
        m = Base.moduleroot(raw_m)
        (m === Main || m === Base || m === Core || m === HCN) && continue
        id = Base.PkgId(m)
        id.uuid === nothing && continue
        id in ids || push!(ids, id)
    end
    return ids
end

function check_pids(pids::Vector{Int}, work::HCN.PathWork)::Nothing
    ids = required_pkg_ids(work)
    me = transport_myid()
    for pid in pids
        pid == me && continue
        for id in ids
            if !(transport_query(Base.root_module_exists, pid, id)::Bool)
                if id == Base.PkgId(HCN)
                    throw(
                        ArgumentError(
                            "process $pid does not have HomotopyContinuation loaded " *
                                "(or HomotopyContinuationCore when used standalone). Run " *
                                "`@everywhere using HomotopyContinuation` (or `@everywhere " *
                                "using HomotopyContinuationCore`) before solving with " *
                                "`DistributedExecutor`.",
                        ),
                    )
                end
                throw(
                    ArgumentError(
                        "process $pid does not have $(id.name) loaded. Run " *
                            "`@everywhere using HomotopyContinuation` (or `@everywhere " *
                            "using $(id.name)`) before solving with `DistributedExecutor`.",
                    ),
                )
            end
        end
    end
    return nothing
end

# A process's thread count is known only there, so it is asked once.
task_counts(exec::HCN.DistributedExecutor, pids::Vector{Int})::Vector{Int} =
    [min(HCN.ntasks(exec), transport_query(Threads.nthreads, pid)::Int) for pid in pids]

# Enough batches per process that a run of expensive paths cannot hold up the
# solve, but never fewer paths than a process has tasks.
function batch_length(exec::HCN.DistributedExecutor, n::Int, ntasks::Vector{Int})::Int
    nprocs = length(ntasks)
    return min(HCN.batch_size(exec), max(cld(n, 8 * nprocs), min(maximum(ntasks), cld(n, nprocs))))
end

# `@sync` wraps a worker failure in nested task/capture layers; report the error
# the user's system actually threw.
function root_cause(@nospecialize(e))
    while true
        if e isa TaskFailedException
            e = e.task.exception
        elseif e isa CompositeException && !isempty(e.exceptions)
            e = e.exceptions[1]
        elseif e isa Distributed.RemoteException
            e = e.captured
        elseif e isa CapturedException
            e = e.ex
        else
            return e
        end
    end
    return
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
    transport_isready(stopflag) && return nothing
    batch = try
        transport_take!(jobs)
    catch e
        (e isa InvalidStateException && transport_isready(stopflag)) && return nothing
        rethrow()
    end
    isempty(batch) && return nothing
    pool = HCN.WorkerPool(work)
    while !isempty(batch)
        rs = try
            HCN.map_paths(ntasks, pool, work, batch)
        catch
            below = results_below_failure(pool, work, batch)
            isempty(below) ||
                transport_put!(out, (first(batch):(first(batch) + length(below) - 1), below))
            rethrow()
        end
        transport_put!(out, (batch, rs))
        transport_isready(stopflag) && break
        batch = try
            transport_take!(jobs)
        catch e
            (e isa InvalidStateException && transport_isready(stopflag)) && break
            rethrow()
        end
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

function spawn_tracking(
        work::W,
        pids::Vector{Int},
        ntasks::Vector{Int},
        jobs::Distributed.RemoteChannel{Channel{UnitRange{Int}}},
        out::Distributed.RemoteChannel{Channel{Tuple{UnitRange{Int}, Vector{R}}}},
        stopflag::Distributed.RemoteChannel{Channel{Bool}},
    )::Task where {R, W <: HCN.PathWork{R}}
    return @async begin
        try
            @sync for (k, pid) in enumerate(pids)
                @async try
                    transport_run(run_batches, pid, work, jobs, out, ntasks[k], stopflag)
                catch
                    # The other processes take no further batch.
                    transport_put!(stopflag, true)
                    rethrow()
                end
            end
        finally
            # Finished or failed, unblock the collector below.
            transport_close(out)
        end
    end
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

    all_pids = HCN.worker_ids(exec)
    check_pids(all_pids, work)
    all_ntasks = task_counts(exec, all_pids)
    bs = batch_length(exec, n, all_ntasks)
    n_batches = cld(n, bs)
    # Receiving a work unit rebuilds the system's evaluator, so a process that
    # could only draw a stop token is left out.
    pids = n_batches < length(all_pids) ? all_pids[1:n_batches] : all_pids
    ntasks = n_batches < length(all_ntasks) ? all_ntasks[1:n_batches] : all_ntasks

    jobs = transport_channel(UnitRange{Int}, n_batches + length(pids))
    out = transport_channel(Tuple{UnitRange{Int}, Vector{R}}, n_batches)
    # One slot for the driver and one per process, so no `put!` can block.
    stopflag = transport_channel(Bool, 1 + length(pids))
    stop_at = Ref(n + 1)
    try
        for j in 1:n_batches
            transport_put!(jobs, idxs[((j - 1) * bs + 1):min(j * bs, n)])
        end
        for _ in pids
            transport_put!(jobs, STOP_TOKEN)
        end

        tracking = spawn_tracking(work, pids, ntasks, jobs, out, stopflag)

        received = falses(n_batches)
        prefix = Ref(0)
        need = Ref(n_batches)
        try
            while prefix[] < need[]
                batch, rs = transport_take!(out)
                first_k = first(batch) - first(idxs) + 1
                copyto!(results, first_k, rs, 1, length(rs))
                for (m, r) in enumerate(rs)
                    k = first_k + m - 1
                    k < stop_at[] || break
                    if HCN.stops_after(stop, r)
                        stop_at[] = k
                        need[] = fld1(k, bs)
                        transport_isready(stopflag) || transport_put!(stopflag, true)
                    end
                end
                # A batch cut short by a failure counts only if the stop is in it.
                last_k = min(first_k + bs - 1, n)
                received[fld1(first_k, bs)] =
                    first_k + length(rs) - 1 >= min(last_k, stop_at[])
                # Reported in position order once every batch below has arrived,
                # so a path above the final stop is never reported.
                while prefix[] < n_batches && received[prefix[] + 1]
                    prefix[] += 1
                    for k in ((prefix[] - 1) * bs + 1):min(prefix[] * bs, n, stop_at[])
                        report(idxs[k], results[k])
                    end
                end
            end
        catch e
            if !(e isa InvalidStateException)
                transport_isready(stopflag) || transport_put!(stopflag, true)
                rethrow()
            end
        end

        # A failure in a needed batch is surfaced rather than the gap; one above the stop
        # position is one the inline loop never reaches.
        try
            wait(tracking)
        catch e
            prefix[] >= need[] || throw(root_cause(e))
        end
        prefix[] >= need[] || error(
            "distributed tracking returned $(prefix[]) of $(need[]) batches",
        )
    finally
        # A stop, interrupt, or failure leaves batches queued; stop workers from
        # drawing further batches and drop what remains.
        transport_isready(stopflag) || transport_put!(stopflag, true)
        transport_close(jobs)
    end
    return resize!(results, min(stop_at[], n))
end
