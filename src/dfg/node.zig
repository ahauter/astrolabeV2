const std = @import("std");
const node = @import("../ast/node.zig");

/// Index into the Dfg value tape.
pub const Id = u32;

/// Sentinel used for absent value links and optional operands.
pub const none: Id = std.math.maxInt(Id);

/// Sentinel used when an op has no payload.
pub const none_data: u32 = std.math.maxInt(u32);

/// Operations understood by the Dfg value tape.
///
/// Operands are stored separately from the value record. A value's fixed
/// operand slots come from `shape`, and its variadic operand count comes from
/// the per-function operand-size tape.
pub const Op = enum(u8) {
    parameter,
    constant,
    external,
    missing,

    store,
    store_ref,
    binary,
    unary,
    call,
    member,
    index,
    slice,
    cast,
    select,

    phi,
    aggregate,
    return_,
    unknown,
};

/// Literal payload kind selected by `Flags.literal_kind`.
pub const LiteralKind = enum(u3) {
    none,
    bool_,
    number,
    string,
    char,
    null,
    other,
};

/// Language-neutral data-flow flags.
pub const Flags = packed struct(u8) {
    is_const: bool = false,
    is_address_taken: bool = false,
    is_variadic: bool = false,
    is_declaration: bool = false,
    is_deref: bool = false,
    literal_kind: LiteralKind = .none,
};

/// Operand layout for an op.
///
/// `fixed` slots are either resolved implicitly from the value stack or
/// explicitly from the operand tape. When `variadic` is set, a count is
/// consumed from the operand-size tape. `explicit` is reserved for ops such as
/// phi whose operands are never stack-resolved.
pub const Shape = struct {
    fixed: u8 = 0,
    variadic: bool = false,
    explicit: bool = false,
};

/// A compact Dfg value record.
///
/// `data` is interpreted by `op`: an interned symbol id, an interned literal
/// id, an operator, or `none_data`. `origin` is an AST node id or `none`.
pub const Value = struct {
    op: Op,
    flags: Flags = .{},
    data: u32 = none_data,
    origin: u32 = none,
};

/// A contiguous per-function slice of the value tape.
pub const FunctionRange = struct {
    ast: node.Id,
    name: node.Id,

    value_start: Id,
    value_end: Id,

    operand_bits_start: usize,
    explicit_operands_start: usize,
    operand_sizes_start: usize,

    entry: Id,

    has_goto: bool = false,
};

pub fn shape(op: Op) Shape {
    return switch (op) {
        .parameter,
        .constant,
        .external,
        .missing,
        .unknown,
        => .{},

        .store => .{ .fixed = 1 },
        .store_ref => .{ .fixed = 2 },
        .binary => .{ .fixed = 2 },
        .unary => .{ .fixed = 1 },
        .call => .{ .fixed = 1, .variadic = true },
        .member => .{ .fixed = 2 },
        .index => .{ .fixed = 2 },
        .slice => .{ .fixed = 4 },
        .cast => .{ .fixed = 1 },
        .select => .{ .fixed = 3 },

        .phi => .{ .variadic = true, .explicit = true },
        .aggregate => .{ .variadic = true },
        .return_ => .{ .variadic = true },
    };
}

pub fn hasExplicitData(op: Op) bool {
    return switch (op) {
        .parameter, .store, .external, .phi => true,
        else => false,
    };
}

test "every op has a valid shape" {
    inline for (@typeInfo(Op).@"enum".field_values) |value| {
        const op: Op = @fromBackingInt(@intCast(value));
        const s = shape(op);
        try std.testing.expect(s.fixed <= node.max_arity);
        if (s.explicit) try std.testing.expect(s.fixed == 0);
    }
}
