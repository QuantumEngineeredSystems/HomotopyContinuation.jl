const BERTINI_NONSINGULAR = 10
const BERTINI_SINGULAR = 15

struct Unspecified end

struct BertiniWitnessPoint
    coords::Vector{ComplexF64}
    point_type::Int
    component::Int
end

struct BertiniCodimBlock
    codim::Int
    points::Vector{BertiniWitnessPoint}
end

mutable struct TokenReader
    data::String
    pos::Int
    filename::String
end

TokenReader(data::String, filename::String) = TokenReader(data, firstindex(data), filename)

@inline function is_ascii_space(b::UInt8)::Bool
    return b == UInt8(' ') || b == UInt8('\n') || b == UInt8('\r') ||
        b == UInt8('\t') || b == UInt8('\v') || b == UInt8('\f')
end

function next_token!(r::TokenReader)::SubString{String}
    bytes = codeunits(r.data)
    n = length(bytes)
    i = r.pos
    @inbounds while i <= n && is_ascii_space(bytes[i])
        i += 1
    end
    i > n && throw(
        ArgumentError(string(r.filename, ": unexpected end of Bertini witness_data file.")),
    )
    start = i
    @inbounds while i <= n && !is_ascii_space(bytes[i])
        i += 1
    end
    r.pos = i
    return SubString(r.data, start, prevind(r.data, i))
end

function read_int!(r::TokenReader, what::String)::Int
    tok = next_token!(r)
    v = tryparse(Int, tok)
    v === nothing && throw(
        ArgumentError(string(r.filename, ": expected ", what, ", got \"", tok, "\".")),
    )
    return v
end

function read_nonneg_int!(r::TokenReader, what::String)::Int
    v = read_int!(r, what)
    v >= 0 || throw(
        ArgumentError(string(r.filename, ": ", what, " must be non-negative, got ", v, ".")),
    )
    return v
end

function read_float!(r::TokenReader, what::String)::Float64
    tok = next_token!(r)
    v = tryparse(Float64, tok)
    v !== nothing && return v
    tok == "@NaN@" && return NaN
    (tok == "@Inf@" || tok == "+@Inf@") && return Inf
    tok == "-@Inf@" && return -Inf
    throw(
        ArgumentError(string(r.filename, ": expected ", what, ", got \"", tok, "\".")),
    )
end

const EXACT_FLOAT64_INT_LIMIT = Int64(1) << 53

function parse_bertini_rational(tok::SubString{String}, filename::String, what::String)::Float64
    slash = findfirst('/', tok)
    if slash === nothing
        v64 = tryparse(Int64, tok)
        v64 !== nothing && return Float64(v64)
        vb = tryparse(BigInt, tok)
        vb === nothing && throw(
            ArgumentError(string(filename, ": expected ", what, ", got \"", tok, "\".")),
        )
        return Float64(vb)
    end
    num_s = SubString(tok, firstindex(tok), prevind(tok, slash))
    den_s = SubString(tok, nextind(tok, slash), lastindex(tok))
    n64 = tryparse(Int64, num_s)
    d64 = tryparse(Int64, den_s)
    if n64 !== nothing && d64 !== nothing
        iszero(d64) && throw(
            ArgumentError(string(filename, ": expected ", what, ", got \"", tok, "\".")),
        )
        if -EXACT_FLOAT64_INT_LIMIT <= n64 <= EXACT_FLOAT64_INT_LIMIT &&
                -EXACT_FLOAT64_INT_LIMIT <= d64 <= EXACT_FLOAT64_INT_LIMIT
            return Float64(n64) / Float64(d64)
        end
        return Float64(BigFloat(n64) / BigFloat(d64))
    end
    nb = tryparse(BigInt, num_s)
    db = tryparse(BigInt, den_s)
    if nb === nothing || db === nothing || iszero(db)
        throw(ArgumentError(string(filename, ": expected ", what, ", got \"", tok, "\".")))
    end
    return Float64(BigFloat(nb) / BigFloat(db))
end

function read_scalar!(r::TokenReader, mp_type::Int, what::String)::Float64
    if mp_type == 2
        return parse_bertini_rational(next_token!(r), r.filename, what)
    end
    return read_float!(r, what)
end

function read_complex!(r::TokenReader, mp_type::Int, what::String)::ComplexF64
    re = read_scalar!(r, mp_type, what)
    im = read_scalar!(r, mp_type, what)
    return complex(re, im)
end

function skip_tokens!(r::TokenReader, count::Int)::Nothing
    bytes = codeunits(r.data)
    n = length(bytes)
    i = r.pos
    @inbounds for _ in 1:count
        while i <= n && is_ascii_space(bytes[i])
            i += 1
        end
        i > n && throw(
            ArgumentError(string(r.filename, ": unexpected end of Bertini witness_data file.")),
        )
        while i <= n && !is_ascii_space(bytes[i])
            i += 1
        end
    end
    r.pos = i
    return nothing
end

function skip_ints!(r::TokenReader, count::Int, what::String)::Nothing
    for _ in 1:count
        read_int!(r, what)
    end
    return nothing
end

function read_codim_block!(
        r::TokenReader, num_vars::Int,
        has_dim::Bool = false, has_codim::Bool = false, target::Int = 0,
    )::BertiniCodimBlock
    codim_val = read_nonneg_int!(r, "codimension")
    num_points = read_nonneg_int!(r, "number of witness points")
    codim_val < num_vars || throw(
        ArgumentError(
            string(
                r.filename, ": codimension ", codim_val,
                " exceeds ambient dimension ", num_vars - 1, ".",
            ),
        ),
    )
    wanted = if has_dim
        num_vars - 1 - codim_val == target
    elseif has_codim
        codim_val == target
    else
        true
    end
    if !wanted
        # Each point record has 4*num_vars + 10 whitespace-delimited tokens.
        skip_tokens!(r, num_points * (4 * num_vars + 10))
        return BertiniCodimBlock(codim_val, BertiniWitnessPoint[])
    end
    points = Vector{BertiniWitnessPoint}(undef, num_points)
    for i in 1:num_points
        # Endpoint precision and coordinates.
        read_int!(r, "endpoint precision")
        coords = Vector{ComplexF64}(undef, num_vars)
        for j in 1:num_vars
            re = read_float!(r, "witness point coordinate")
            im = read_float!(r, "witness point coordinate")
            coords[j] = complex(re, im)
        end
        # Previous path approximation (unused).
        read_int!(r, "last approximation precision")
        skip_tokens!(r, 2 * num_vars)
        # Condition number, corank, smallest nonzero SV, largest zero SV.
        read_float!(r, "condition number")
        read_int!(r, "corank")
        read_float!(r, "smallest nonzero singular value")
        read_float!(r, "largest zero singular value")
        # Type (10 = nonsingular, 15 = singular), multiplicity, component, deflations.
        pt_type = read_int!(r, "witness point type")
        if pt_type != BERTINI_NONSINGULAR && pt_type != BERTINI_SINGULAR
            throw(
                ArgumentError(
                    string(
                        r.filename, ": unexpected witness point type ", pt_type,
                        " (expected ", BERTINI_NONSINGULAR, " or ", BERTINI_SINGULAR, ").",
                    ),
                ),
            )
        end
        read_int!(r, "multiplicity")
        comp = read_int!(r, "component number")
        read_int!(r, "deflations needed")
        points[i] = BertiniWitnessPoint(coords, pt_type, comp)
    end
    return BertiniCodimBlock(codim_val, points)
end

function select_codim_block(
        blocks::Vector{BertiniCodimBlock},
        num_vars::Int,
        has_dim::Bool,
        has_codim::Bool,
        target::Int,
        filename::String,
    )::Int
    isempty(blocks) && throw(
        ArgumentError(string(filename, ": Bertini witness_data file contains no witness sets.")),
    )
    if has_dim
        idx = findfirst(b -> num_vars - 1 - b.codim == target, blocks)
        if idx === nothing
            avail = Int[num_vars - 1 - b.codim for b in blocks]
            throw(
                ArgumentError(
                    string(
                        filename, ": no witness set of dimension ", target,
                        " (available dimensions: ", avail, ").",
                    ),
                ),
            )
        end
        return idx
    elseif has_codim
        idx = findfirst(b -> b.codim == target, blocks)
        if idx === nothing
            avail = Int[b.codim for b in blocks]
            throw(
                ArgumentError(
                    string(
                        filename, ": no witness set of codimension ", target,
                        " (available codimensions: ", avail, ").",
                    ),
                ),
            )
        end
        return idx
    elseif length(blocks) == 1
        return 1
    else
        avail = Int[num_vars - 1 - b.codim for b in blocks]
        throw(
            ArgumentError(
                string(
                    filename, ": witness_data contains multiple dimensions (", avail,
                    "); pass `dim` or `codim` to select one.",
                ),
            ),
        )
    end
end

function read_selected_slice!(
        r::TokenReader,
        num_codims::Int,
        selected_idx::Int,
        mp_type::Int,
    )::Matrix{ComplexF64}
    B_selected = Matrix{ComplexF64}(undef, 0, 0)
    for idx in 1:num_codims
        a_rows = read_nonneg_int!(r, "randomization matrix row count")
        a_cols = read_nonneg_int!(r, "randomization matrix column count")
        skip_tokens!(r, 2 * a_rows * a_cols)
        skip_ints!(r, a_rows * a_cols, "homogenization exponent")

        h_size = read_nonneg_int!(r, "homogenizing vector length")
        skip_tokens!(r, 2 * h_size)
        # Homogenizing variable constant.
        skip_tokens!(r, 2)

        b_rows = read_nonneg_int!(r, "linear slice row count")
        b_cols = read_nonneg_int!(r, "linear slice column count")
        if idx == selected_idx
            B_selected = Matrix{ComplexF64}(undef, b_rows, b_cols)
            for i in 1:b_rows, j in 1:b_cols
                B_selected[i, j] = read_complex!(r, mp_type, "linear slice coefficient")
            end
        else
            skip_tokens!(r, 2 * b_rows * b_cols)
        end

        p_size = read_nonneg_int!(r, "patch vector length")
        skip_tokens!(r, 2 * p_size)
    end
    return B_selected
end

function build_bertini_subspace(
        B::Matrix{ComplexF64},
        n::Int,
        num_vars::Int,
        expected_dim::Int,
        projective::Bool,
        filename::String,
    )::AffineSubspace{ComplexF64}
    b_rows, b_cols = size(B)
    b_rows == expected_dim || throw(
        ArgumentError(
            string(
                filename, ": linear slice has ", b_rows, " row(s), expected ",
                expected_dim, " for dimension ", expected_dim, ".",
            ),
        ),
    )
    b_rows == 0 && return full_subspace(n)
    b_cols == num_vars || throw(
        ArgumentError(
            string(
                filename, ": linear slice has ", b_cols, " column(s), expected ",
                num_vars, ".",
            ),
        ),
    )
    all(isfinite, B) || throw(
        ArgumentError(string(filename, ": linear slice contains non-finite coefficients.")),
    )
    if projective
        return AffineSubspace(B)
    end
    # Bertini's affine slice equations are B[:, 1] + B[:, 2:end] * x = 0.
    A = Matrix{ComplexF64}(B[:, 2:num_vars])
    b = Vector{ComplexF64}(undef, b_rows)
    for i in 1:b_rows
        b[i] = -B[i, 1]
    end
    return AffineSubspace(A, b)
end

function matches_singularity(pt_type::Int, singularity::Singularity.T)::Bool
    singularity == Singularity.ANY && return true
    singularity == Singularity.NONSINGULAR && return pt_type == BERTINI_NONSINGULAR
    return pt_type == BERTINI_SINGULAR
end

function extract_bertini_points(
        block::BertiniCodimBlock,
        n::Int,
        expected_dim::Int,
        projective::Bool,
        has_component::Bool,
        target_component::Int,
        singularity::Singularity.T,
        filename::String,
    )::Vector{Vector{ComplexF64}}
    if has_component
        found = any(pt -> pt.component == target_component, block.points)
        if !found
            comps = sort!(unique!(Int[pt.component for pt in block.points if pt.component >= 0]))
            throw(
                ArgumentError(
                    string(
                        filename, ": no component ", target_component, " in dimension ",
                        expected_dim, " (available components: ", comps, ").",
                    ),
                ),
            )
        end
    end
    points = Vector{ComplexF64}[]
    for pt in block.points
        has_component && pt.component != target_component && continue
        matches_singularity(pt.point_type, singularity) || continue
        all(isfinite, pt.coords) || throw(
            ArgumentError(
                string(filename, ": witness point has non-finite coordinates."),
            ),
        )
        if projective
            all(iszero, pt.coords) && throw(
                ArgumentError(
                    string(filename, ": projective witness point is identically zero."),
                ),
            )
            push!(points, copy(pt.coords))
        else
            h = pt.coords[1]
            iszero(h) && throw(
                ArgumentError(
                    string(
                        filename, ": affine witness point has zero homogenizing coordinate " *
                            "and cannot be dehomogenized.",
                    ),
                ),
            )
            x = Vector{ComplexF64}(undef, n)
            for j in 1:n
                x[j] = pt.coords[j + 1] / h
            end
            all(isfinite, x) || throw(
                ArgumentError(
                    string(filename, ": witness point overflowed during dehomogenization."),
                ),
            )
            push!(points, x)
        end
    end
    return points
end

function read_witness_data_core(
        filename::String,
        F::System,
        has_dim::Bool,
        has_codim::Bool,
        target::Int,
        has_component::Bool,
        target_component::Int,
        singularity::Singularity.T,
    )::WitnessSet
    n = nvariables(F)
    hom = is_homogeneous(F)
    r = TokenReader(read(filename, String), filename)

    num_vars = read_nonneg_int!(r, "number of variables")
    num_codims = read_nonneg_int!(r, "number of codimensions")
    num_vars >= 1 || throw(
        ArgumentError(string(filename, ": number of variables must be positive, got ", num_vars, ".")),
    )

    affine = num_vars == n + 1
    projective = num_vars == n && hom
    if !affine && !projective
        if num_vars == n
            throw(
                ArgumentError(
                    string(
                        filename, " declares ", num_vars, " variables matching `nvariables(F) == ",
                        n, "`, which requires a homogeneous `System`; for an affine system " *
                            "Bertini prepends a homogenizing coordinate (", n + 1, " variables).",
                    ),
                ),
            )
        end
        expected = hom ? "$(n + 1) (affine) or $n (projective)" : "$(n + 1)"
        throw(
            ArgumentError(
                string(
                    filename, " declares ", num_vars, " variables, expected ", expected,
                    " for a system in ", n, " variables.",
                ),
            ),
        )
    end

    blocks = Vector{BertiniCodimBlock}(undef, num_codims)
    for idx in 1:num_codims
        blocks[idx] = read_codim_block!(r, num_vars, has_dim, has_codim, target)
    end

    sentinel = read_int!(r, "section separator")
    sentinel == -1 || throw(
        ArgumentError(
            string(
                filename, ": expected -1 after witness points section, got ", sentinel, ".",
            ),
        ),
    )
    mp_type = read_int!(r, "MPType")
    mp_type in (0, 1, 2) || throw(
        ArgumentError(
            string(
                filename, ": unsupported Bertini MPType ", mp_type, " (expected 0, 1, or 2).",
            ),
        ),
    )

    selected_idx = select_codim_block(blocks, num_vars, has_dim, has_codim, target, filename)
    B = read_selected_slice!(r, num_codims, selected_idx, mp_type)

    block = blocks[selected_idx]
    expected_dim = num_vars - 1 - block.codim
    L = build_bertini_subspace(B, n, num_vars, expected_dim, projective, filename)
    points = extract_bertini_points(
        block, n, expected_dim, projective, has_component, target_component, singularity, filename,
    )
    geometry = projective ? Geometry.PROJECTIVE : Geometry.AFFINE
    return WitnessSet(F, L, points; geometry)
end

parse_witness_dim_spec(::Unspecified, ::Unspecified)::Tuple{Bool, Bool, Int} = (false, false, 0)
parse_witness_dim_spec(d::Integer, ::Unspecified)::Tuple{Bool, Bool, Int} =
    (true, false, checked_dimension(d, :dim))
parse_witness_dim_spec(::Unspecified, c::Integer)::Tuple{Bool, Bool, Int} =
    (false, true, checked_dimension(c, :codim))
parse_witness_dim_spec(::Integer, ::Integer) = throw(
    ArgumentError("`read_witness_data` takes at most one of `dim` and `codim`."),
)

parse_witness_component(::Unspecified)::Tuple{Bool, Int} = (false, 0)
parse_witness_component(c::Integer)::Tuple{Bool, Int} =
    (true, checked_dimension(c, :component))

"""
    read_witness_data(filename, F; dim, codim, component,
                      singularity = Singularity.NONSINGULAR) -> WitnessSet

Read a Bertini `witness_data` file for the parameter-free system `F`, dehomogenize
the witness points, reconstruct the linear slice, and return a [`WitnessSet`](@ref).

Bertini's positive-dimensional solvers prepend a homogenizing coordinate for an
affine variable group (`nvariables(F) + 1` coordinates in the file) and keep the
original coordinates for a homogeneous variable group (`nvariables(F)` coordinates,
requiring a homogeneous `F`). Both double-precision (`MPType = 0`), fixed
multiprecision (`MPType = 1`), and adaptive multiprecision (`MPType = 2`, rational
slice coefficients) files are supported.

## Options

* `dim`, `codim`: select a single dimension or codimension when the file contains
  multiple nonempty codimensions. May be omitted when the file contains only one.
  Give at most one.
* `component`: select a single 0-based Bertini component index within the chosen
  dimension. By default every matching point of that dimension is kept.
* `singularity = Singularity.NONSINGULAR`: filter witness points by Bertini's
  nonsingular (`10`) or singular (`15`) classification; pass `Singularity.ANY` to
  keep both.
"""
function read_witness_data(
        filename::AbstractString,
        F_in::SystemInput;
        dim::Union{Unspecified, Integer} = Unspecified(),
        codim::Union{Unspecified, Integer} = Unspecified(),
        component::Union{Unspecified, Integer} = Unspecified(),
        singularity::Singularity.T = Singularity.NONSINGULAR,
    )::WitnessSet
    F = as_system(F_in)
    check_witness_system(F, "`read_witness_data`")
    has_dim, has_codim, target = parse_witness_dim_spec(dim, codim)
    has_component, target_component = parse_witness_component(component)
    return read_witness_data_core(
        String(filename), F, has_dim, has_codim, target,
        has_component, target_component, singularity,
    )
end
