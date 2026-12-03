const std = @import("std");

/// Index into the Bonsai node tape.
pub const Id = u32;

/// Sentinel used for absent node links and optional child slots.
pub const none: Id = std.math.maxInt(Id);

/// Sentinel used when a node kind has no payload.
pub const none_data: u32 = std.math.maxInt(u32);

/// A block payload stores the number of top-level child values in that block.
pub const BlockSize = u32;

/// Maximum number of child slots any node kind currently has.
pub const max_arity: usize = 8;

/// Node kinds understood by the Bonsai tape.
///
/// A node's structure is defined by its kind and the tape order. No parent,
/// child, or sibling links are stored.
pub const Kind = enum(u8) {
    root,
    none,
    unknown,

    function,
    parameter,
    variableDeclaration,

    assignment,
    binaryExpression,
    unaryExpression,
    conditionalExpression,
    call,
    memberAccess,
    indexAccess,
    slice,

    ifStatement,
    elseStatement,
    whileLoop,
    doWhileLoop,
    forLoop,
    forEachLoop,
    loop,
    switchStatement,
    caseStatement,
    defaultCase,
    returnStatement,
    breakStatement,
    continueStatement,
    throwStatement,
    yieldStatement,
    deferStatement,
    tryStatement,
    catchClause,
    label,
    gotoStatement,
    fallthroughStatement,
    goStatement,
    sendStatement,
    receiveStatement,
    labeledStatement,

    importDeclaration,
    typeAlias,
    classDeclaration,
    structDeclaration,
    enumDeclaration,
    interfaceDeclaration,
    traitDeclaration,
    lambda,
    blockStatement,
    blockExpression,
    pointerType,
    arrayType,
    sliceType,
    mapType,
    channelType,
    functionType,
    genericType,
    typeInstantiation,

    identifier,
    typeIdentifier,
    stringLiteral,
    numberLiteral,
    charLiteral,
    boolLiteral,
    nullLiteral,
    iota,
    comment,

    awaitExpression,
    castExpression,
    newExpression,
    arrayLiteral,
    mapLiteral,
    tupleLiteral,
    setLiteral,
    keyValuePair,
    spread,
    rangeExpression,
    compositeLiteral,
};

/// Language-neutral modifier flags.
pub const Flags = packed struct(u8) {
    is_public: bool = false,
    is_exported: bool = false,
    is_static: bool = false,
    is_async: bool = false,
    is_const: bool = false,
    is_mut: bool = false,
    is_variadic: bool = false,
    is_generator: bool = false,
};

/// Compact payload interpretation is selected by `Node.kind`.
pub const Node = struct {
    kind: Kind,
    flags: Flags = .{},
    data: u32 = none_data,
};

/// Operators stored inline in `Node.data` for expression/assignment kinds.
pub const Operator = enum(u8) {
    add,
    sub,
    mul,
    div,
    mod,
    pow,

    eq,
    ne,
    lt,
    le,
    gt,
    ge,

    logical_and,
    logical_or,
    logical_not,
    bit_and,
    bit_or,
    bit_xor,
    bit_clear,
    bit_not,
    shl,
    shr,

    assign,
    add_assign,
    sub_assign,
    mul_assign,
    div_assign,
    mod_assign,
    pow_assign,
    and_assign,
    or_assign,
    xor_assign,
    shl_assign,
    shr_assign,

    inc,
    dec,
    address_of,
    deref,
    receive,
    negate,
    positive,
    spread,
    in,
    not_in,
    is,
    is_not,
    other,
};

pub const Shape = struct {
    arity: u8,
    block_mask: u8 = 0,
};

/// Return the fixed child shape for a kind.
///
/// Bit N in `block_mask` means child slot N is a block value. Block values are
/// not nodes; they are represented by entries in the separate block-size list.
pub fn shape(kind: Kind) Shape {
    return switch (kind) {
        .root => .{ .arity = 1, .block_mask = 0b1 },
        .none => .{ .arity = 0 },
        .unknown => .{ .arity = 1, .block_mask = 0b1 },

        .function => .{ .arity = 4, .block_mask = 0b1010 },
        .parameter => .{ .arity = 3 },
        .variableDeclaration => .{ .arity = 3 },

        .assignment => .{ .arity = 2 },
        .binaryExpression => .{ .arity = 2 },
        .unaryExpression => .{ .arity = 1 },
        .conditionalExpression => .{ .arity = 3 },
        .call => .{ .arity = 2, .block_mask = 0b10 },
        .memberAccess => .{ .arity = 2 },
        .indexAccess => .{ .arity = 2 },
        .slice => .{ .arity = 4 },

        .ifStatement => .{ .arity = 2, .block_mask = 0b10 },
        .elseStatement => .{ .arity = 1, .block_mask = 0b1 },
        .whileLoop => .{ .arity = 2, .block_mask = 0b10 },
        .doWhileLoop => .{ .arity = 2, .block_mask = 0b01 },
        .forLoop => .{ .arity = 4, .block_mask = 0b1000 },
        .forEachLoop => .{ .arity = 3, .block_mask = 0b100 },
        .loop => .{ .arity = 2, .block_mask = 0b10 },
        .switchStatement => .{ .arity = 2, .block_mask = 0b10 },
        .caseStatement => .{ .arity = 2, .block_mask = 0b10 },
        .defaultCase => .{ .arity = 1, .block_mask = 0b1 },
        .returnStatement => .{ .arity = 1 },
        .breakStatement => .{ .arity = 1 },
        .continueStatement => .{ .arity = 1 },
        .throwStatement => .{ .arity = 1 },
        .yieldStatement => .{ .arity = 1 },
        .deferStatement => .{ .arity = 1 },
        .tryStatement => .{ .arity = 3, .block_mask = 0b111 },
        .catchClause => .{ .arity = 2, .block_mask = 0b10 },
        .label => .{ .arity = 1 },
        .gotoStatement => .{ .arity = 1 },
        .fallthroughStatement => .{ .arity = 0 },
        .goStatement => .{ .arity = 1 },
        .sendStatement => .{ .arity = 2 },
        .receiveStatement => .{ .arity = 2 },
        .labeledStatement => .{ .arity = 2, .block_mask = 0b10 },

        .importDeclaration => .{ .arity = 2 },
        .typeAlias => .{ .arity = 2 },
        .classDeclaration => .{ .arity = 3, .block_mask = 0b110 },
        .structDeclaration => .{ .arity = 3, .block_mask = 0b110 },
        .enumDeclaration => .{ .arity = 3, .block_mask = 0b110 },
        .interfaceDeclaration => .{ .arity = 3, .block_mask = 0b110 },
        .traitDeclaration => .{ .arity = 3, .block_mask = 0b110 },
        .lambda => .{ .arity = 2, .block_mask = 0b11 },
        .blockStatement => .{ .arity = 1, .block_mask = 0b1 },
        .blockExpression => .{ .arity = 1, .block_mask = 0b1 },
        .pointerType => .{ .arity = 1 },
        .arrayType => .{ .arity = 2 },
        .sliceType => .{ .arity = 1 },
        .mapType => .{ .arity = 2 },
        .channelType => .{ .arity = 1 },
        .functionType => .{ .arity = 2, .block_mask = 0b01 },
        .genericType => .{ .arity = 2, .block_mask = 0b10 },
        .typeInstantiation => .{ .arity = 2, .block_mask = 0b10 },

        .identifier,
        .typeIdentifier,
        .stringLiteral,
        .numberLiteral,
        .charLiteral,
        .boolLiteral,
        .nullLiteral,
        .iota,
        .comment,
        => .{ .arity = 0 },

        .awaitExpression => .{ .arity = 1 },
        .castExpression => .{ .arity = 2 },
        .newExpression => .{ .arity = 2, .block_mask = 0b10 },
        .arrayLiteral => .{ .arity = 1, .block_mask = 0b1 },
        .mapLiteral => .{ .arity = 1, .block_mask = 0b1 },
        .tupleLiteral => .{ .arity = 1, .block_mask = 0b1 },
        .setLiteral => .{ .arity = 1, .block_mask = 0b1 },
        .keyValuePair => .{ .arity = 2 },
        .spread => .{ .arity = 1 },
        .rangeExpression => .{ .arity = 2 },
        .compositeLiteral => .{ .arity = 2, .block_mask = 0b10 },
    };
}

pub fn blockSlotCount(kind: Kind) u8 {
    return @popCount(shape(kind).block_mask);
}

pub fn hasBlockSlot(kind: Kind, slot: usize) bool {
    if (slot >= 8) return false;
    return (shape(kind).block_mask & (@as(u8, 1) << @intCast(slot))) != 0;
}

pub fn operatorCount() u32 {
    return @typeInfo(Operator).@"enum".field_names.len;
}

test "every kind has a shape" {
    inline for (@typeInfo(Kind).@"enum".field_values) |value| {
        const kind: Kind = @fromBackingInt(@intCast(value));
        const s = shape(kind);
        try std.testing.expect(s.arity <= max_arity);
        try std.testing.expect(s.block_mask >> @intCast(s.arity) == 0);
    }
}
