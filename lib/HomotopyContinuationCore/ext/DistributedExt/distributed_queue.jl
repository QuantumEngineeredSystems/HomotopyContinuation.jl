# Only queue-item work is handed out; the driver keeps the queue and admits results in job
# order. A handoff costs about one work item, so rounds travel as batches, not single jobs.

struct QueueSession{J, R}
    exec::HCN.DistributedExecutor
    jobs::Distributed.RemoteChannel{Channel{Tuple{Int, Vector{J}}}}
    out::Distributed.RemoteChannel{Channel{Tuple{Int, Vector{R}}}}
    ntasks::Vector{Int}
end

const QUEUE_ITEMS_PER_TASK = 4

function serve_queue_rounds(
        work::W,
        jobs::Distributed.RemoteChannel{Channel{Tuple{Int, Vector{J}}}},
        out::Distributed.RemoteChannel{Channel{Tuple{Int, Vector{R}}}},
        ntasks::Int,
    )::Nothing where {R, W <: HCN.PathWork{R}, J}
    offset, batch = take!(jobs)
    isempty(batch) && return nothing
    pool = HCN.WorkerPool(work)
    while !isempty(batch)
        tracked = Vector{R}(undef, length(batch))
        below = Ref(0)
        try
            HCN.map_queue!(
                ntasks, pool, work, batch, (_, k, r) -> (tracked[k] = r; below[] = k; false),
            )
        catch
            # The queue admits every position below a failure, and a stop among
            # them makes the failure one the inline loop never reaches.
            below[] > 0 && put!(out, (offset, tracked[1:below[]]))
            rethrow()
        end
        put!(out, (offset, tracked))
        offset, batch = take!(jobs)
    end
    return nothing
end

# A failed process closes the channels; the results it sent below its failure are
# still drained.
function track_round!(
        tracked::Vector{R}, rounds::QueueSession{J, R}, jobs::Vector{J},
    )::Int where {J, R}
    n = length(jobs)
    resize!(tracked, n)
    received = falses(n)
    bs = batch_length(rounds.exec, n, rounds.ntasks)
    try
        nbatches = 0
        for lo in 1:bs:n
            put!(rounds.jobs, (lo - 1, jobs[lo:min(lo + bs - 1, n)]))
            nbatches += 1
        end
        for _ in 1:nbatches
            offset, rs = take!(rounds.out)
            copyto!(tracked, offset + 1, rs, 1, length(rs))
            received[(offset + 1):(offset + length(rs))] .= true
        end
    catch e
        e isa InvalidStateException || rethrow()
    end
    prefix = 0
    while prefix < n && received[prefix + 1]
        prefix += 1
    end
    return prefix
end

# The rounds admit with the driver's own worker state, which runs nothing else.
function HCN.map_queue!(
        rounds::QueueSession{J, R}, pool::HCN.WorkerPool, work::HCN.PathWork{R},
        jobs::Vector{J}, admit::A,
    )::Nothing where {J, R, A}
    round = QUEUE_ITEMS_PER_TASK * sum(rounds.ntasks)
    tracked = R[]
    HCN.with_worker_state(pool, work) do state
        k = 0
        while k < length(jobs)
            m = min(round, length(jobs) - k)
            prefix = track_round!(tracked, rounds, jobs[(k + 1):(k + m)])
            for i in 1:prefix
                k += 1
                admit(state, k, tracked[i])::Bool && return nothing
            end
            prefix < m && throw(InvalidStateException("a queue-worker process failed", :closed))
        end
    end
    return nothing
end

function HCN.with_queue_workers(
        f::F, exec::HCN.DistributedExecutor, work::HCN.PathWork{R}, ::Type{J},
    ) where {F, R, J}
    pids = HCN.worker_ids(exec)
    check_pids(pids, work)
    # The driver needs the exact count to size the rounds.
    ntasks = task_counts(exec, pids)
    jobs = transport_channel(Tuple{Int, Vector{J}}, typemax(Int))
    out = transport_channel(Tuple{Int, Vector{R}}, typemax(Int))
    # The first failure, in the order the processes failed; the others follow from
    # the channels it closed.
    failures = Exception[]
    failed = Base.Event()
    try
        tracking = @async begin
            try
                @sync for (k, pid) in enumerate(pids)
                    @async try
                        transport_run(
                            serve_queue_rounds, pid, work, jobs, out, ntasks[k],
                        )
                    catch e
                        push!(failures, e)
                        # A failed or lost process unblocks the driver and, by
                        # closing the job channel, every other process.
                        close(out)
                        close(jobs)
                        notify(failed)
                    end
                end
            finally
                # Finished or failed, unblock the driver.
                close(out)
                notify(failed)
            end
        end

        retcode = try
            f(QueueSession{J, R}(exec, jobs, out, ntasks))
        catch e
            # A closed channel: a process failed and `failures` has its error.
            # Do not block on surviving workers that may still be compiling or
            # finishing a batch once a failure has already ended the run.
            e isa InvalidStateException || rethrow()
            close(jobs)
            wait(failed)
            isempty(failures) || throw(root_cause(first(failures)))
            rethrow()
        end
        # The run is complete, so a process that failed above the stop, or while
        # the stop tokens go out, changes nothing.
        try
            for _ in pids
                put!(jobs, (0, J[]))
            end
        catch e
            e isa InvalidStateException || rethrow()
        end
        try
            wait(tracking)
        catch e
            e isa InterruptException && rethrow()
        end
        return retcode
    finally
        close(jobs)
    end
end
