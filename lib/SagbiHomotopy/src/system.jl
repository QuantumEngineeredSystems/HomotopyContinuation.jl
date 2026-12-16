# Horizontally parameterized polynomial systems for SAGBI homotopy.

"""
    SagbiSystem(coefficients, basis; variables = Expression[])
    SagbiSystem(linear_equations, basis, aux_variables; variables = Expression[])
    SagbiSystem(linear_equations, basis; variables = Expression[])

A square horizontally parameterized polynomial system consisting of `m` blocks:
for each block `r = 1..m`, `basis[r]` is a vector of `k_r` polynomials in
`variables`, and `coefficients[r]` is a `d_r x k_r` matrix defining `d_r`
linear combinations `coefficients[r] * basis[r] = 0`, with `sum(d_r) == length(variables)`.

For unmixed systems (`m = 1`), `coefficients` may be a single matrix and `basis`
a single vector of polynomials. Linear equations in auxiliary variables are also
accepted and converted to coefficient matrices at construction time.
"""
struct SagbiSystem
    variables::Vector{Expression}
    basis::Vector{Vector{Expression}}
    coefficients::Vector{Matrix{ComplexF64}}
end

variables(S::SagbiSystem)::Vector{Expression} = S.variables
nvariables(S::SagbiSystem)::Int = length(S.variables)

"""
    basis(S::SagbiSystem) -> Vector{Vector{Expression}}

Return the blocks of basis polynomials of `S`.
"""
basis(S::SagbiSystem)::Vector{Vector{Expression}} = S.basis

"""
    coefficients(S::SagbiSystem) -> Vector{Matrix{ComplexF64}}

Return the linear coefficient matrices of `S`, one per basis block.
"""
coefficients(S::SagbiSystem)::Vector{Matrix{ComplexF64}} = S.coefficients

"""
    nblocks(S::SagbiSystem) -> Int

Return the number of multiprojective blocks in `S`.
"""
nblocks(S::SagbiSystem)::Int = length(S.basis)

"""
    expressions(S::SagbiSystem) -> Vector{Expression}

Expand `S` into its `n` polynomial equations `coefficients[r] * basis[r]`.
"""
function expressions(S::SagbiSystem)::Vector{Expression}
    eqs = Expression[]
    for r in 1:nblocks(S)
        A = S.coefficients[r]
        B = S.basis[r]
        for i in axes(A, 1)
            acc = Expression(0)
            first_term = true
            for j in axes(A, 2)
                c = A[i, j]
                iszero(c) && continue
                c_expr = isreal(c) ? Expression(real(c)) : Expression(c)
                term = c_expr * B[j]
                if first_term
                    acc = term
                    first_term = false
                else
                    acc = acc + term
                end
            end
            push!(eqs, acc)
        end
    end
    return eqs
end

function System(S::SagbiSystem)::System
    return System(expressions(S); variables = S.variables)
end

function validate_sagbi_system(
        vars::Vector{Expression},
        groups::Vector{Vector{Expression}},
        mats::Vector{Matrix{ComplexF64}},
    )::Nothing
    length(groups) == length(mats) || throw(
        ArgumentError(
            "number of coefficient blocks ($(length(mats))) does not match number of basis blocks ($(length(groups))).",
        ),
    )
    total_eqs = 0
    for r in eachindex(groups)
        dr, kr = size(mats[r])
        kr == length(groups[r]) || throw(
            ArgumentError(
                "block $r has $kr coefficient column(s) but $(length(groups[r])) basis polynomial(s).",
            ),
        )
        all(isfinite, mats[r]) || throw(
            ArgumentError("coefficient matrix for block $r contains non-finite entries."),
        )
        total_eqs += dr
    end
    n = length(vars)
    n > 0 || throw(ArgumentError("SagbiSystem requires at least one variable."))
    total_eqs == n || throw(
        ArgumentError(
            "SagbiSystem must be square: got $total_eqs equation(s) in $n variable(s).",
        ),
    )
    return nothing
end

# Unmixed constructor: single matrix + single vector of polynomials
function SagbiSystem(
        A::AbstractMatrix{<:Number},
        B::AbstractVector;
        variables::AbstractVector = Expression[],
    )::SagbiSystem
    groups = normalize_basis(B)
    length(groups) == 1 || throw(
        ArgumentError("a single coefficient matrix requires an unmixed basis (1 block), got $(length(groups)) blocks."),
    )
    vars = infer_basis_variables(groups, variables)
    mats = Matrix{ComplexF64}[Matrix{ComplexF64}(A)]
    validate_sagbi_system(vars, groups, mats)
    return SagbiSystem(vars, groups, mats)
end

# Semimixed constructor: vector of matrices + vector of basis blocks
function SagbiSystem(
        As::AbstractVector{<:AbstractMatrix{<:Number}},
        Bs::AbstractVector;
        variables::AbstractVector = Expression[],
    )::SagbiSystem
    groups = normalize_basis(Bs)
    vars = infer_basis_variables(groups, variables)
    mats = Matrix{ComplexF64}[Matrix{ComplexF64}(A) for A in As]
    validate_sagbi_system(vars, groups, mats)
    return SagbiSystem(vars, groups, mats)
end

function linear_equations_to_matrix(
        eqs::AbstractVector, aux_vars::Vector{Expression}, block_idx::Int,
    )::Matrix{ComplexF64}
    d = length(eqs)
    k = length(aux_vars)
    A = zeros(ComplexF64, d, k)
    for i in 1:d
        e = convert(Expression, eqs[i])
        E, C = exponents_coefficients(e, aux_vars)
        for j in axes(E, 2)
            col = @view E[:, j]
            deg = 0
            pos = 0
            @inbounds for p in 1:k
                cp = Int(col[p])
                deg += cp
                if cp == 1
                    pos = p
                end
            end
            (deg == 1 && pos != 0) || throw(
                ArgumentError(
                    "equation $i of block $block_idx is not homogeneous linear in the auxiliary variables.",
                ),
            )
            A[i, pos] += C[j]
        end
    end
    return A
end

function normalize_expr_blocks(x::AbstractVector)::Vector{Vector{Expression}}
    isempty(x) && throw(ArgumentError("linear equations cannot be empty."))
    if first(x) isa AbstractVector
        all(b -> b isa AbstractVector, x) ||
            throw(ArgumentError("linear equations must be either a flat vector or a vector of blocks."))
        blocks = Vector{Expression}[
            Expression[convert(Expression, e) for e in blk] for blk in x
        ]
        all(!isempty, blocks) || throw(ArgumentError("linear equation blocks cannot be empty."))
        return blocks
    else
        return Vector{Expression}[Expression[convert(Expression, e) for e in x]]
    end
end

function normalize_var_blocks(x::AbstractVector)::Vector{Vector{Expression}}
    isempty(x) && throw(ArgumentError("auxiliary variables cannot be empty."))
    if first(x) isa AbstractVector
        all(b -> b isa AbstractVector, x) ||
            throw(ArgumentError("auxiliary variables must be either a flat vector or a vector of blocks."))
        blocks = Vector{Expression}[
            collect(Expression, as_variables(blk)) for blk in x
        ]
        all(!isempty, blocks) || throw(ArgumentError("auxiliary variable blocks cannot be empty."))
        return blocks
    else
        return Vector{Expression}[collect(Expression, as_variables(x))]
    end
end

# Constructor from linear expressions with explicit auxiliary variables
function SagbiSystem(
        lin_eqs::AbstractVector,
        Bs::AbstractVector,
        aux_vars::AbstractVector;
        variables::AbstractVector = Expression[],
    )::SagbiSystem
    groups = normalize_basis(Bs)
    eq_blocks = normalize_expr_blocks(lin_eqs)
    var_blocks = normalize_var_blocks(aux_vars)
    length(eq_blocks) == length(groups) == length(var_blocks) || throw(
        ArgumentError(
            "number of equation blocks ($(length(eq_blocks))), basis blocks ($(length(groups))), " *
                "and auxiliary variable blocks ($(length(var_blocks))) must match.",
        ),
    )
    mats = Matrix{ComplexF64}[
        linear_equations_to_matrix(eq_blocks[r], var_blocks[r], r) for r in eachindex(groups)
    ]
    vars = infer_basis_variables(groups, variables)
    validate_sagbi_system(vars, groups, mats)
    return SagbiSystem(vars, groups, mats)
end

# Constructor from linear expressions inferring auxiliary variables per block
function SagbiSystem(
        lin_eqs::AbstractVector,
        Bs::AbstractVector;
        variables::AbstractVector = Expression[],
    )::SagbiSystem
    groups = normalize_basis(Bs)
    eq_blocks = normalize_expr_blocks(lin_eqs)
    length(eq_blocks) == length(groups) || throw(
        ArgumentError(
            "number of equation blocks ($(length(eq_blocks))) does not match number of basis blocks ($(length(groups))).",
        ),
    )
    var_blocks = Vector{Vector{Expression}}(undef, length(eq_blocks))
    for r in eachindex(eq_blocks)
        av = collect(Expression, StraightLinePrograms.variables(eq_blocks[r]))
        length(av) == length(groups[r]) || throw(
            ArgumentError(
                "block $r has $(length(av)) inferred auxiliary variable(s) but $(length(groups[r])) basis polynomial(s); " *
                    "pass `aux_variables` explicitly when some basis elements have zero coefficients.",
            ),
        )
        var_blocks[r] = av
    end
    mats = Matrix{ComplexF64}[
        linear_equations_to_matrix(eq_blocks[r], var_blocks[r], r) for r in eachindex(groups)
    ]
    vars = infer_basis_variables(groups, variables)
    validate_sagbi_system(vars, groups, mats)
    return SagbiSystem(vars, groups, mats)
end

function Base.show(io::IO, S::SagbiSystem)
    print(
        io, "SagbiSystem in ", nvariables(S), " variable(s) with ",
        nblocks(S), " block(s) of sizes ", [length(b) for b in S.basis],
    )
    return nothing
end

"""
    detect_horizontal_structure(F::System; tol = 1e-12) -> SagbiSystem

Group monomials with equal coefficients in each equation of `F` to extract a
candidate unmixed horizontally parameterized [`SagbiSystem`](@ref).
"""
function detect_horizontal_structure(F::System; tol::Float64 = 1.0e-12)::SagbiSystem
    (isfinite(tol) && tol >= 0.0) || throw(ArgumentError("tol must be finite and non-negative, got $tol."))
    vars = collect(Expression, variables(F))
    exprs = collect(Expression, expressions(F))
    n = length(exprs)
    n == length(vars) || throw(
        ArgumentError("detect_horizontal_structure requires a square system, got $n equations in $(length(vars)) variables."),
    )

    basis_map = Dict{Vector{Vector{Int}}, Int}()
    basis_exprs = Expression[]
    eq_entries = Vector{Vector{Tuple{Int, ComplexF64}}}(undef, n)

    for i in 1:n
        E, C = exponents_coefficients(exprs[i], vars)
        nterms = size(E, 2)
        # Hash-grid coefficient bucketing: O(nterms) average time with exact `tol` matching.
        # Cell width >= 2 * tol guarantees |real(c1) - real(c2)| <= tol => |gx1 - gx2| <= 1.
        cell = max(2.0 * tol, 1.0e-12)
        inv_cell = inv(cell)
        grid = Dict{Tuple{Int64, Int64}, Vector{Int}}()
        groups_c = ComplexF64[]
        groups_exps = Vector{Vector{Int}}[]
        overflow_groups = Int[]
        for j in 1:nterms
            c = C[j]
            abs(c) <= tol && continue
            exp_vec = Int.(E[:, j])
            re_s = real(c) * inv_cell
            im_s = imag(c) * inv_cell
            in_grid = isfinite(re_s) && isfinite(im_s) && abs(re_s) < 1.0e15 && abs(im_s) < 1.0e15
            matched = 0
            if in_grid
                gx = floor(Int64, re_s)
                gy = floor(Int64, im_s)
                best_k = typemax(Int)
                for dx in -1:1, dy in -1:1
                    key = (gx + dx, gy + dy)
                    haskey(grid, key) || continue
                    for k in grid[key]
                        if k < best_k && abs(groups_c[k] - c) <= tol
                            best_k = k
                        end
                    end
                end
                if !isempty(overflow_groups)
                    for k in overflow_groups
                        if k < best_k && abs(groups_c[k] - c) <= tol
                            best_k = k
                        end
                    end
                end
                if best_k < typemax(Int)
                    matched = best_k
                end
                if matched == 0
                    push!(groups_c, c)
                    new_k = length(groups_c)
                    push!(groups_exps, [exp_vec])
                    push!(get!(grid, (gx, gy), Int[]), new_k)
                else
                    push!(groups_exps[matched], exp_vec)
                end
            else
                for k in eachindex(groups_c)
                    if abs(groups_c[k] - c) <= tol
                        matched = k
                        break
                    end
                end
                if matched == 0
                    push!(groups_c, c)
                    new_k = length(groups_c)
                    push!(groups_exps, [exp_vec])
                    push!(overflow_groups, new_k)
                else
                    push!(groups_exps[matched], exp_vec)
                end
            end
        end

        entries = Tuple{Int, ComplexF64}[]
        for k in eachindex(groups_c)
            exps = sort!(groups_exps[k])
            bidx = get(basis_map, exps, 0)
            if bidx == 0
                bidx = length(basis_exprs) + 1
                basis_map[exps] = bidx
                p = Expression(0)
                for (t_idx, ev) in enumerate(exps)
                    m = monomial_expression(vars, ev)
                    p = t_idx == 1 ? m : p + m
                end
                push!(basis_exprs, p)
            end
            push!(entries, (bidx, groups_c[k]))
        end
        eq_entries[i] = entries
    end

    A = zeros(ComplexF64, n, length(basis_exprs))
    for i in 1:n
        for (bidx, c) in eq_entries[i]
            A[i, bidx] += c
        end
    end
    return SagbiSystem(vars, [basis_exprs], [A])
end
