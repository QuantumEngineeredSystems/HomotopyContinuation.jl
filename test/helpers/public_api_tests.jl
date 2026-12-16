# Static check that every ordinary test file in a package test directory uses only
# exported or `public` symbols from the checked repository modules.

function _walk_ast(f, ex)
    f(ex)
    if ex isa Expr
        for arg in ex.args
            _walk_ast(f, arg)
        end
    end
    return nothing
end

function _last_symbol(ex)
    ex isa Symbol && return ex
    ex isa QuoteNode && return ex.value isa Symbol ? ex.value : nothing
    ex isa Expr && !isempty(ex.args) && return _last_symbol(ex.args[end])
    return nothing
end

function _import_path(ex)
    if ex isa Expr && ex.head == :.
        syms = Symbol[]
        for arg in ex.args
            arg isa Symbol || return Symbol[]
            push!(syms, arg)
        end
        return syms
    end
    return Symbol[]
end

function _resolve_public_path!(offenders, path_str, root_mod::Module, tail::AbstractVector{Symbol})
    cur = root_mod
    for sym in tail
        if !Base.ispublic(cur, sym)
            push!(offenders, (path_str, "non-public import: $(nameof(cur)).$sym"))
            return nothing
        end
        isdefined(cur, sym) || return nothing
        val = getfield(cur, sym)
        val isa Module || return nothing
        cur = val
    end
    return cur
end

function _imported_symbol(item)
    if item isa Expr && item.head == :as
        return _last_symbol(item.args[1])
    end
    return _last_symbol(item)
end

function check_tests_use_public_api(
        test_dir::AbstractString,
        checked_modules::Tuple{Vararg{Module}},
    )::Vector{Tuple{String, String}}
    by_name = Dict{Symbol, Module}(nameof(m) => m for m in checked_modules)
    offenders = Tuple{String, String}[]

    for (dir, _, files) in walkdir(test_dir)
        rel_dir = relpath(dir, test_dir)
        parts = splitpath(rel_dir)
        # `test/internal/` holds white-box unit tests of internal mathematical kernels so
        # internal helpers need not be declared `public`.
        if !isempty(parts) && parts[1] in ("quality", "helpers", "extensive", "internal")
            continue
        end
        for file in sort(files)
            endswith(file, ".jl") || continue
            rel_dir == "." && file == "runtests.jl" && continue
            path = joinpath(dir, file)
            ast = Meta.parseall(read(path, String); filename = path)
            aliases = Dict{Symbol, Module}(by_name)

            # First pass: collect module aliases and validate explicit imports.
            _walk_ast(ast) do ex
                ex isa Expr || return
                if ex.head == :using || ex.head == :import
                    for arg in ex.args
                        if arg isa Expr && arg.head == :as && length(arg.args) == 2
                            mpath = _import_path(arg.args[1])
                            alias = arg.args[2]
                            if !isempty(mpath) && haskey(by_name, mpath[1])
                                mod = by_name[mpath[1]]
                                if length(mpath) == 1
                                    alias isa Symbol && (aliases[alias] = mod)
                                else
                                    resolved = _resolve_public_path!(offenders, path, mod, @view(mpath[2:end]))
                                    resolved !== nothing && alias isa Symbol && (aliases[alias] = resolved)
                                end
                            end
                        elseif arg isa Expr && arg.head == :.
                            mpath = _import_path(arg)
                            if length(mpath) >= 2 && haskey(by_name, mpath[1])
                                _resolve_public_path!(offenders, path, by_name[mpath[1]], @view(mpath[2:end]))
                            end
                        elseif arg isa Expr && arg.head == :(:) && length(arg.args) >= 2
                            mpath = _import_path(arg.args[1])
                            isempty(mpath) && continue
                            haskey(by_name, mpath[1]) || continue
                            src_mod = mpath[1]
                            mod = length(mpath) == 1 ? by_name[src_mod] :
                                _resolve_public_path!(offenders, path, by_name[src_mod], @view(mpath[2:end]))
                            mod === nothing && continue
                            for item in arg.args[2:end]
                                if item isa Expr && item.head == :as && length(item.args) == 2
                                    orig = _last_symbol(item.args[1])
                                    alias = item.args[2]
                                    if orig === nameof(mod) && alias isa Symbol
                                        aliases[alias] = mod
                                        continue
                                    end
                                end
                                sym = _imported_symbol(item)
                                sym === nothing && continue
                                sym === nameof(mod) && continue
                                if !Base.ispublic(mod, sym)
                                    push!(offenders, (path, "non-public import: $(nameof(mod)).$sym"))
                                end
                            end
                        end
                    end
                elseif ex.head == :(=) && length(ex.args) == 2
                    lhs, rhs = ex.args
                    if lhs isa Symbol && rhs isa Symbol && haskey(aliases, rhs)
                        aliases[lhs] = aliases[rhs]
                    end
                end
            end

            # Second pass: validate qualified accesses and forbid reflection into modules.
            _walk_ast(ast) do ex
                ex isa Expr || return
                if ex.head == :. && length(ex.args) == 2 &&
                        ex.args[1] isa Symbol && ex.args[2] isa QuoteNode &&
                        ex.args[2].value isa Symbol
                    mod = get(aliases, ex.args[1], nothing)
                    if mod !== nothing
                        sym = ex.args[2].value
                        if !Base.ispublic(mod, sym)
                            push!(offenders, (path, "non-public qualified access: $(ex.args[1]).$sym"))
                        end
                    end
                elseif ex.head == :call && length(ex.args) >= 2
                    callee = _last_symbol(ex.args[1])
                    if callee in (:getfield, :getproperty, :eval) &&
                            ex.args[2] isa Symbol && haskey(aliases, ex.args[2])
                        push!(offenders, (path, "module reflection: $callee($(ex.args[2]), ...)"))
                    end
                elseif ex.head == :macrocall && length(ex.args) >= 3 &&
                        _last_symbol(ex.args[1]) === Symbol("@eval") &&
                        ex.args[3] isa Symbol && haskey(aliases, ex.args[3])
                    push!(offenders, (path, "module @eval: @eval $(ex.args[3]) ..."))
                end
            end
        end
    end

    return offenders
end
