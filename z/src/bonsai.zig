const std = @import("std");
const node = @import("node.zig");
const span = @import("span.zig");

pub const Id = node.Id;
pub const BlockSize = node.BlockSize;
pub const Span = span.Span;
pub const SpanTape = span.SpanTape;

const InternedStrings = struct {
    pub const empty: InternedStrings = .{};

    map: std.StringHashMapUnmanaged(node.Id) = .empty,
    values: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *InternedStrings, gpa: std.mem.Allocator) void {
        self.map.deinit(gpa);
        self.values.deinit(gpa);
    }

    fn intern(
        self: *InternedStrings,
        arena: *std.heap.ArenaAllocator,
        gpa: std.mem.Allocator,
        value: []const u8,
    ) !node.Id {
        if (self.map.get(value)) |id| return id;

        const owned = try arena.allocator().dupe(u8, value);
        const id = std.math.cast(node.Id, self.values.items.len) orelse
            return error.TooManyValues;

        try self.values.append(gpa, owned);
        errdefer _ = self.values.pop();
        try self.map.put(gpa, owned, id);
        return id;
    }

    fn get(self: *const InternedStrings, id: u32) []const u8 {
        return self.values.items[id];
    }
};

/// A compact post-order AST tape.
///
/// Nodes are stored in left-tree/post-order. Child relationships are recovered
/// from each kind's fixed shape plus the separate block-size list. No parent,
/// child, or sibling links are stored.
pub const Bonsai = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    nodes: std.MultiArrayList(node.Node) = .empty,
    block_sizes: std.ArrayList(node.BlockSize) = .empty,
    identifiers: InternedStrings = .empty,
    string_literals: InternedStrings = .empty,
    number_literals: InternedStrings = .empty,
    opaque_kinds: InternedStrings = .empty,

    /// Optional parallel span tape. Node ids index directly into the tape.
    span_tape: ?*SpanTape = null,

    /// Span recorded for the next append when the tape is enabled. The
    /// converter updates this as it enters/leaves tree-sitter nodes.
    current_span: Span = .zero,

    pub const Error = error{
        OutOfMemory,
        TooManyNodes,
        TooManyValues,
        InvalidBlockCount,
        SpanTapeAlreadyEnabled,
    };

    pub const ValidateError = error{
        InvalidTree,
        InvalidData,
        InvalidBlockCount,
        InvalidSpanCount,
        MissingRoot,
    };

    pub fn init(allocator: std.mem.Allocator) Bonsai {
        return .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
    }

    pub fn deinit(self: *Bonsai) void {
        const gpa = self.allocator;
        if (self.span_tape) |tape| {
            tape.deinit();
            gpa.destroy(tape);
            self.span_tape = null;
        }
        self.identifiers.deinit(gpa);
        self.string_literals.deinit(gpa);
        self.number_literals.deinit(gpa);
        self.opaque_kinds.deinit(gpa);
        self.block_sizes.deinit(gpa);
        self.nodes.deinit(gpa);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn internIdentifier(self: *Bonsai, value: []const u8) !node.Id {
        return self.identifiers.intern(&self.arena, self.allocator, value);
    }

    pub fn internStringLiteral(self: *Bonsai, value: []const u8) !node.Id {
        return self.string_literals.intern(&self.arena, self.allocator, value);
    }

    pub fn internNumberLiteral(self: *Bonsai, value: []const u8) !node.Id {
        return self.number_literals.intern(&self.arena, self.allocator, value);
    }

    pub fn internOpaqueKind(self: *Bonsai, value: []const u8) !node.Id {
        return self.opaque_kinds.intern(&self.arena, self.allocator, value);
    }

    pub fn identifierValue(self: *const Bonsai, id: u32) []const u8 {
        return self.identifiers.get(id);
    }

    pub fn stringLiteralValue(self: *const Bonsai, id: u32) []const u8 {
        return self.string_literals.get(id);
    }

    pub fn numberLiteralValue(self: *const Bonsai, id: u32) []const u8 {
        return self.number_literals.get(id);
    }

    pub fn opaqueKindValue(self: *const Bonsai, id: u32) []const u8 {
        return self.opaque_kinds.get(id);
    }

    pub fn appendNode(
        self: *Bonsai,
        kind: node.Kind,
        flags: node.Flags,
        data: u32,
    ) !node.Id {
        return self.appendNodeWithBlocks(kind, flags, data, &.{});
    }

    /// Append a node after its children.
    ///
    /// `block_sizes` are supplied in left-to-right block-slot order. They are
    /// appended to the global list in reverse block-slot order so the decoder
    /// can consume them while walking child slots from right to left.
    pub fn appendNodeWithBlocks(
        self: *Bonsai,
        kind: node.Kind,
        flags: node.Flags,
        data: u32,
        block_sizes: []const node.BlockSize,
    ) !node.Id {
        return self.appendNodeWithBlocksAt(self.current_span, kind, flags, data, block_sizes);
    }

    /// Like `appendNodeWithBlocks`, but records `span_value` for this node when
    /// the span tape is enabled.
    pub fn appendNodeWithBlocksAt(
        self: *Bonsai,
        span_value: Span,
        kind: node.Kind,
        flags: node.Flags,
        data: u32,
        block_sizes: []const node.BlockSize,
    ) !node.Id {
        const expected: usize = @intCast(node.blockSlotCount(kind));
        if (block_sizes.len != expected) return error.InvalidBlockCount;

        try self.nodes.ensureUnusedCapacity(self.allocator, 1);
        try self.block_sizes.ensureUnusedCapacity(self.allocator, expected);
        if (self.span_tape) |tape| try tape.ensureUnusedCapacity(1);

        const id = std.math.cast(node.Id, self.nodes.len) orelse
            return error.TooManyNodes;

        // Both tapes have reserved capacity, so they cannot desync here.
        if (self.span_tape) |tape| tape.appendAssumeCapacity(span_value);

        self.nodes.appendAssumeCapacity(.{
            .kind = kind,
            .flags = flags,
            .data = data,
        });

        var i = expected;
        while (i > 0) {
            i -= 1;
            self.block_sizes.appendAssumeCapacity(block_sizes[i]);
        }

        return id;
    }

    pub fn appendNone(self: *Bonsai) !node.Id {
        return self.appendNodeWithBlocksAt(.zero, .none, .{}, node.none_data, &.{});
    }

    pub fn appendIdentifier(self: *Bonsai, value: []const u8) !node.Id {
        return self.appendNode(.identifier, .{}, try self.internIdentifier(value));
    }

    pub fn appendTypeIdentifier(self: *Bonsai, value: []const u8) !node.Id {
        return self.appendNode(.typeIdentifier, .{}, try self.internIdentifier(value));
    }

    pub fn appendStringLiteral(self: *Bonsai, value: []const u8) !node.Id {
        return self.appendNode(.stringLiteral, .{}, try self.internStringLiteral(value));
    }

    pub fn appendNumberLiteral(self: *Bonsai, value: []const u8) !node.Id {
        return self.appendNode(.numberLiteral, .{}, try self.internNumberLiteral(value));
    }

    pub fn appendBoolLiteral(self: *Bonsai, value: bool) !node.Id {
        return self.appendNode(.boolLiteral, .{}, @intFromBool(value));
    }

    pub fn nodeCount(self: *const Bonsai) usize {
        return self.nodes.len;
    }

    pub fn blockCount(self: *const Bonsai) usize {
        return self.block_sizes.items.len;
    }

    pub fn blockSizes(self: *const Bonsai) []const node.BlockSize {
        return self.block_sizes.items;
    }

    /// Enable a parallel span tape. `source` is borrowed for raw-text lookups.
    pub fn enableSpanTape(self: *Bonsai, source: []const u8) !void {
        if (self.span_tape != null) return error.SpanTapeAlreadyEnabled;

        const tape = try self.allocator.create(SpanTape);
        errdefer self.allocator.destroy(tape);
        tape.* = SpanTape.init(self.allocator, source);
        errdefer tape.deinit();

        // Keep the tape aligned if nodes already exist.
        while (tape.len() < self.nodes.len) {
            try tape.append(.zero);
        }

        self.span_tape = tape;
    }

    pub fn spanTape(self: *const Bonsai) ?*const SpanTape {
        return self.span_tape;
    }

    pub fn spanAt(self: *const Bonsai, id: node.Id) Span {
        if (self.span_tape) |tape| return tape.get(id);
        return .zero;
    }

    pub fn textAt(self: *const Bonsai, id: node.Id) ?[]const u8 {
        if (self.span_tape) |tape| return tape.text(id);
        return null;
    }

    pub fn identifierCount(self: *const Bonsai) usize {
        return self.identifiers.values.items.len;
    }

    pub fn stringLiteralCount(self: *const Bonsai) usize {
        return self.string_literals.values.items.len;
    }

    pub fn numberLiteralCount(self: *const Bonsai) usize {
        return self.number_literals.values.items.len;
    }

    pub fn opaqueKindCount(self: *const Bonsai) usize {
        return self.opaque_kinds.values.items.len;
    }

    pub fn kindAt(self: *const Bonsai, id: node.Id) node.Kind {
        return self.nodes.items(.kind)[id];
    }

    pub fn dataAt(self: *const Bonsai, id: node.Id) u32 {
        return self.nodes.items(.data)[id];
    }

    pub fn flagsAt(self: *const Bonsai, id: node.Id) node.Flags {
        return self.nodes.items(.flags)[id];
    }

    pub fn get(self: *const Bonsai, id: node.Id) node.Node {
        return self.nodes.get(id);
    }

    /// Validate the tape's fixed-arity structure and block-size accounting.
    ///
    /// This walks the tape with a stack-length counter. Each block consumes its
    /// top-level values and is itself consumed as one child value by its owner.
    pub fn validate(self: *const Bonsai) ValidateError!void {
        if (self.nodes.len == 0) return error.MissingRoot;
        if (self.span_tape) |tape| {
            if (tape.len() != self.nodes.len) return error.InvalidSpanCount;
        }

        const kinds = self.nodes.items(.kind);
        const datas = self.nodes.items(.data);

        var stack_len: usize = 0;
        var block_cursor: usize = 0;

        var i: usize = 0;
        while (i < self.nodes.len) : (i += 1) {
            const kind = kinds[i];
            try self.validateData(kind, datas[i]);

            const sh = node.shape(kind);
            var slot: usize = sh.arity;
            while (slot > 0) {
                slot -= 1;
                if (node.hasBlockSlot(kind, slot)) {
                    if (block_cursor >= self.block_sizes.items.len)
                        return error.InvalidBlockCount;

                    const size: usize = self.block_sizes.items[block_cursor];
                    block_cursor += 1;

                    if (size > stack_len) return error.InvalidTree;
                    stack_len -= size;
                } else {
                    if (stack_len == 0) return error.InvalidTree;
                    stack_len -= 1;
                }
            }

            stack_len += 1;
        }

        if (block_cursor != self.block_sizes.items.len) return error.InvalidBlockCount;
        if (stack_len != 1) return error.InvalidTree;
        if (kinds[self.nodes.len - 1] != .root) return error.MissingRoot;
    }

    /// A temporary, materialized view of the tape. The Bonsai itself still
    /// stores no parent/child links; this is allocated only when a consumer
    /// wants an explicit tree.
    pub const DecodedValue = union(enum) {
        node: DecodedNode,
        block: []DecodedValue,
    };

    pub const DecodedNode = struct {
        id: node.Id,
        children: []DecodedValue,
    };

    pub const Decoded = struct {
        arena: std.heap.ArenaAllocator,
        root: DecodedValue,

        pub fn deinit(self: *Decoded) void {
            self.arena.deinit();
            self.* = undefined;
        }
    };

    pub fn decode(self: *const Bonsai, allocator: std.mem.Allocator) !Decoded {
        try self.validate();

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const arena_allocator = arena.allocator();

        var stack = std.ArrayList(DecodedValue).empty;
        defer stack.deinit(allocator);

        var block_cursor: usize = 0;
        var node_index: usize = 0;
        while (node_index < self.nodes.len) : (node_index += 1) {
            const kind = self.nodes.items(.kind)[node_index];
            const sh = node.shape(kind);

            var slot_values: [node.max_arity]DecodedValue = undefined;

            var slot: usize = sh.arity;
            while (slot > 0) {
                slot -= 1;
                if (node.hasBlockSlot(kind, slot)) {
                    const size: usize = self.block_sizes.items[block_cursor];
                    block_cursor += 1;

                    const start = stack.items.len - size;
                    const block_values = try arena_allocator.alloc(DecodedValue, size);
                    @memcpy(block_values, stack.items[start..]);
                    stack.shrinkRetainingCapacity(start);

                    slot_values[slot] = .{ .block = block_values };
                } else {
                    slot_values[slot] = stack.pop().?;
                }
            }

            const children = try arena_allocator.alloc(DecodedValue, sh.arity);
            @memcpy(children, slot_values[0..sh.arity]);

            try stack.append(allocator, .{
                .node = .{
                    .id = @intCast(node_index),
                    .children = children,
                },
            });
        }

        return .{
            .arena = arena,
            .root = stack.items[0],
        };
    }

    fn validateData(self: *const Bonsai, kind: node.Kind, data: u32) ValidateError!void {
        switch (kind) {
            .identifier, .typeIdentifier => {
                if (data >= self.identifiers.values.items.len) return error.InvalidData;
            },
            .stringLiteral, .charLiteral, .comment => {
                if (data >= self.string_literals.values.items.len) return error.InvalidData;
            },
            .numberLiteral => {
                if (data >= self.number_literals.values.items.len) return error.InvalidData;
            },
            .unknown => {
                if (data >= self.opaque_kinds.values.items.len) return error.InvalidData;
            },
            .boolLiteral => {
                if (data > 1) return error.InvalidData;
            },
            .binaryExpression, .unaryExpression, .assignment => {
                if (data == node.none_data) return error.InvalidData;
                if (data >= node.operatorCount()) return error.InvalidData;
            },
            else => {
                if (data != node.none_data) return error.InvalidData;
            },
        }
    }
};

test "post-order expression tape" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("a");
    _ = try tree.appendIdentifier("b");
    _ = try tree.appendNodeWithBlocks(
        .binaryExpression,
        .{},
        @backingInt(node.Operator.add),
        &.{},
    );
    _ = try tree.appendIdentifier("c");
    _ = try tree.appendNodeWithBlocks(
        .binaryExpression,
        .{},
        @backingInt(node.Operator.mul),
        &.{},
    );
    _ = try tree.appendNodeWithBlocks(.root, .{}, node.none_data, &.{1});

    try tree.validate();

    try std.testing.expectEqualSlices(
        node.Kind,
        &.{
            .identifier,
            .identifier,
            .binaryExpression,
            .identifier,
            .binaryExpression,
            .root,
        },
        tree.nodes.items(.kind),
    );

    try std.testing.expectEqual(
        @as(u32, @backingInt(node.Operator.add)),
        tree.dataAt(2),
    );
    try std.testing.expectEqual(
        @as(u32, @backingInt(node.Operator.mul)),
        tree.dataAt(4),
    );
}

test "function with parameter and empty body" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("f");

    _ = try tree.appendIdentifier("n");
    _ = try tree.appendNone();
    _ = try tree.appendNone();
    _ = try tree.appendNode(.parameter, .{}, node.none_data);

    _ = try tree.appendNone();
    _ = try tree.appendNodeWithBlocks(
        .function,
        .{ .is_public = true },
        node.none_data,
        &.{ 1, 0 },
    );
    _ = try tree.appendNodeWithBlocks(.root, .{}, node.none_data, &.{1});

    try tree.validate();

    try std.testing.expectEqual(@as(usize, 8), tree.nodeCount());
    try std.testing.expectEqual(@as(usize, 3), tree.blockCount());
    try std.testing.expectEqualSlices(
        node.BlockSize,
        &.{ 0, 1, 1 },
        tree.blockSizes(),
    );
}

test "nested then and else blocks" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("f");

    _ = try tree.appendNone();

    _ = try tree.appendIdentifier("x");
    _ = try tree.appendNone();
    _ = try tree.appendNode(.returnStatement, .{}, node.none_data);
    _ = try tree.appendNodeWithBlocks(
        .ifStatement,
        .{},
        node.none_data,
        &.{1},
    );
    _ = try tree.appendNodeWithBlocks(
        .elseStatement,
        .{},
        node.none_data,
        &.{0},
    );

    _ = try tree.appendNodeWithBlocks(
        .function,
        .{},
        node.none_data,
        &.{ 0, 2 },
    );
    _ = try tree.appendNodeWithBlocks(.root, .{}, node.none_data, &.{1});

    try tree.validate();

    try std.testing.expectEqualSlices(
        node.BlockSize,
        &.{ 1, 0, 2, 0, 1 },
        tree.blockSizes(),
    );
}

test "validation rejects incomplete nodes" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("a");
    _ = try tree.appendNode(.binaryExpression, .{}, @backingInt(node.Operator.add));

    try std.testing.expectError(error.InvalidTree, tree.validate());
}

test "validation rejects block count mismatch" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    try std.testing.expectError(
        error.InvalidBlockCount,
        tree.appendNodeWithBlocks(
            .function,
            .{},
            node.none_data,
            &.{},
        ),
    );
}

test "interning deduplicates values" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    const a = try tree.internIdentifier("name");
    const b = try tree.internIdentifier("name");
    const c = try tree.internIdentifier("other");

    try std.testing.expectEqual(a, b);
    try std.testing.expect(a != c);
    try std.testing.expectEqualStrings("name", tree.identifierValue(a));
    try std.testing.expectEqualStrings("other", tree.identifierValue(c));
}

test "decode reconstructs block children" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("a");
    _ = try tree.appendIdentifier("b");
    _ = try tree.appendNode(.binaryExpression, .{}, @backingInt(node.Operator.add));
    _ = try tree.appendNodeWithBlocks(.root, .{}, node.none_data, &.{1});

    var decoded = try tree.decode(std.testing.allocator);
    defer decoded.deinit();

    const root_node = switch (decoded.root) {
        .node => |n| n,
        .block => unreachable,
    };

    try std.testing.expectEqual(@as(usize, 1), root_node.children.len);

    const block = switch (root_node.children[0]) {
        .block => |values| values,
        .node => unreachable,
    };

    try std.testing.expectEqual(@as(usize, 1), block.len);

    const expr = switch (block[0]) {
        .node => |n| n,
        .block => unreachable,
    };

    try std.testing.expectEqual(node.Kind.binaryExpression, tree.kindAt(expr.id));
    try std.testing.expectEqual(@as(usize, 2), expr.children.len);
}

test "span tape stays aligned with the node tape" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    const source = "alpha beta";
    try tree.enableSpanTape(source);

    tree.current_span = .{ .start = 0, .end = 5 };
    const first = try tree.appendIdentifier("alpha");
    try std.testing.expectEqualStrings("alpha", tree.textAt(first).?);
    try std.testing.expectEqual(Span{ .start = 0, .end = 5 }, tree.spanAt(first));

    _ = try tree.appendNone();
    try std.testing.expect(tree.spanAt(first).hasSource());
    try std.testing.expect(tree.textAt(first + 1) == null);

    tree.current_span = .{ .start = 6, .end = 10 };
    _ = try tree.appendIdentifier("beta");
    const second = try tree.appendNodeWithBlocks(.root, .{}, node.none_data, &.{3});
    try std.testing.expectEqualStrings("beta", tree.textAt(second - 1).?);

    try tree.validate();
    try std.testing.expectEqual(tree.nodeCount(), tree.spanTape().?.len());
}

test "span tape tracks zero for synthetic nodes behind existing nodes" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("a");
    _ = try tree.appendNone();

    try tree.enableSpanTape("ab");
    _ = try tree.appendNodeWithBlocks(.root, .{}, node.none_data, &.{2});
    try tree.validate();

    try std.testing.expectEqual(@as(usize, 3), tree.spanTape().?.len());
    try std.testing.expect(!tree.spanAt(0).hasSource());
    try std.testing.expect(!tree.spanAt(1).hasSource());
    try std.testing.expect(!tree.spanAt(2).hasSource());
}

test "spanAt and textAt are inert when the tape is disabled" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    const id = try tree.appendIdentifier("a");
    try std.testing.expect(tree.spanTape() == null);
    try std.testing.expectEqual(Span.zero, tree.spanAt(id));
    try std.testing.expect(tree.textAt(id) == null);
}

test "enableSpanTape rejects a second tape" {
    var tree = Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    try tree.enableSpanTape("a");
    try std.testing.expectError(error.SpanTapeAlreadyEnabled, tree.enableSpanTape("a"));
}
