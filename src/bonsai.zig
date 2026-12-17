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
        for (self.values.items) |value| gpa.free(value);
        self.map.deinit(gpa);
        self.values.deinit(gpa);
    }

    fn intern(
        self: *InternedStrings,
        gpa: std.mem.Allocator,
        value: []const u8,
    ) !node.Id {
        if (self.map.get(value)) |id| return id;

        const owned = try gpa.dupe(u8, value);
        errdefer gpa.free(owned);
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

    pub fn init() Bonsai {
        return .{};
    }

    pub fn deinit(self: *Bonsai, allocator: std.mem.Allocator) void {
        if (self.span_tape) |tape| {
            tape.deinit(allocator);
            allocator.destroy(tape);
            self.span_tape = null;
        }
        self.identifiers.deinit(allocator);
        self.string_literals.deinit(allocator);
        self.number_literals.deinit(allocator);
        self.opaque_kinds.deinit(allocator);
        self.block_sizes.deinit(allocator);
        self.nodes.deinit(allocator);
        self.* = undefined;
    }

    pub fn internIdentifier(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.identifiers.intern(allocator, value);
    }

    pub fn internStringLiteral(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.string_literals.intern(allocator, value);
    }

    pub fn internNumberLiteral(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.number_literals.intern(allocator, value);
    }

    pub fn internOpaqueKind(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.opaque_kinds.intern(allocator, value);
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
        allocator: std.mem.Allocator,
        kind: node.Kind,
        flags: node.Flags,
        data: u32,
    ) !node.Id {
        return self.appendNodeWithBlocks(allocator, kind, flags, data, &.{});
    }

    /// Append a node after its children.
    ///
    /// `block_sizes` are supplied in left-to-right block-slot order. They are
    /// appended to the global list in reverse block-slot order so the decoder
    /// can consume them while walking child slots from right to left.
    pub fn appendNodeWithBlocks(
        self: *Bonsai,
        allocator: std.mem.Allocator,
        kind: node.Kind,
        flags: node.Flags,
        data: u32,
        block_sizes: []const node.BlockSize,
    ) !node.Id {
        return self.appendNodeWithBlocksAt(allocator, self.current_span, kind, flags, data, block_sizes);
    }

    /// Like `appendNodeWithBlocks`, but records `span_value` for this node when
    /// the span tape is enabled.
    pub fn appendNodeWithBlocksAt(
        self: *Bonsai,
        allocator: std.mem.Allocator,
        span_value: Span,
        kind: node.Kind,
        flags: node.Flags,
        data: u32,
        block_sizes: []const node.BlockSize,
    ) !node.Id {
        const expected: usize = @intCast(node.blockSlotCount(kind));
        if (block_sizes.len != expected) return error.InvalidBlockCount;

        try self.nodes.ensureUnusedCapacity(allocator, 1);
        try self.block_sizes.ensureUnusedCapacity(allocator, expected);
        if (self.span_tape) |tape| try tape.ensureUnusedCapacity(allocator, 1);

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

    pub fn appendNone(self: *Bonsai, allocator: std.mem.Allocator) !node.Id {
        return self.appendNodeWithBlocksAt(allocator, .zero, .none, .{}, node.none_data, &.{});
    }

    pub fn appendIdentifier(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.appendNode(allocator, .identifier, .{}, try self.internIdentifier(allocator, value));
    }

    pub fn appendTypeIdentifier(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.appendNode(allocator, .typeIdentifier, .{}, try self.internIdentifier(allocator, value));
    }

    pub fn appendStringLiteral(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.appendNode(allocator, .stringLiteral, .{}, try self.internStringLiteral(allocator, value));
    }

    pub fn appendNumberLiteral(self: *Bonsai, allocator: std.mem.Allocator, value: []const u8) !node.Id {
        return self.appendNode(allocator, .numberLiteral, .{}, try self.internNumberLiteral(allocator, value));
    }

    pub fn appendBoolLiteral(self: *Bonsai, allocator: std.mem.Allocator, value: bool) !node.Id {
        return self.appendNode(allocator, .boolLiteral, .{}, @intFromBool(value));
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
    pub fn enableSpanTape(self: *Bonsai, allocator: std.mem.Allocator, source: []const u8) !void {
        if (self.span_tape != null) return error.SpanTapeAlreadyEnabled;

        const tape = try allocator.create(SpanTape);
        errdefer allocator.destroy(tape);
        tape.* = SpanTape.init(source);
        errdefer tape.deinit(allocator);

        // Keep the tape aligned if nodes already exist.
        while (tape.len() < self.nodes.len) {
            try tape.append(allocator, .zero);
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
        root: DecodedValue,

        pub fn deinit(self: *Decoded, allocator: std.mem.Allocator) void {
            deinitDecodedValue(allocator, self.root);
            self.* = undefined;
        }
    };

    fn deinitDecodedValue(allocator: std.mem.Allocator, value: DecodedValue) void {
        switch (value) {
            .node => |n| {
                for (n.children) |child| deinitDecodedValue(allocator, child);
                allocator.free(n.children);
            },
            .block => |values| {
                for (values) |child| deinitDecodedValue(allocator, child);
                allocator.free(values);
            },
        }
    }

    pub fn decode(self: *const Bonsai, allocator: std.mem.Allocator) !Decoded {
        try self.validate();

        var stack = std.ArrayList(DecodedValue).empty;
        defer stack.deinit(allocator);
        errdefer for (stack.items) |item| deinitDecodedValue(allocator, item);

        var block_cursor: usize = 0;
        var node_index: usize = 0;
        while (node_index < self.nodes.len) : (node_index += 1) {
            const kind = self.nodes.items(.kind)[node_index];
            const sh = node.shape(kind);

            var slot_values: [node.max_arity]DecodedValue = undefined;
            var pending: [node.max_arity]DecodedValue = undefined;
            var pending_count: usize = 0;
            errdefer for (pending[0..pending_count]) |value| deinitDecodedValue(allocator, value);

            var slot: usize = sh.arity;
            while (slot > 0) {
                slot -= 1;
                if (node.hasBlockSlot(kind, slot)) {
                    const size: usize = self.block_sizes.items[block_cursor];
                    block_cursor += 1;

                    const start = stack.items.len - size;
                    const block_values = try allocator.alloc(DecodedValue, size);
                    @memcpy(block_values, stack.items[start..]);
                    stack.shrinkRetainingCapacity(start);

                    slot_values[slot] = .{ .block = block_values };
                } else {
                    slot_values[slot] = stack.pop().?;
                }
                pending[pending_count] = slot_values[slot];
                pending_count += 1;
            }

            const children = try allocator.alloc(DecodedValue, sh.arity);
            @memcpy(children, slot_values[0..sh.arity]);
            pending_count = 0;

            const decoded_value: DecodedValue = .{
                .node = .{
                    .id = @intCast(node_index),
                    .children = children,
                },
            };
            errdefer deinitDecodedValue(allocator, decoded_value);
            try stack.append(allocator, decoded_value);
        }

        return .{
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
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendIdentifier(std.testing.allocator, "b");
    _ = try tree.appendNodeWithBlocks(
        std.testing.allocator,
        .binaryExpression,
        .{},
        @backingInt(node.Operator.add),
        &.{},
    );
    _ = try tree.appendIdentifier(std.testing.allocator, "c");
    _ = try tree.appendNodeWithBlocks(
        std.testing.allocator,
        .binaryExpression,
        .{},
        @backingInt(node.Operator.mul),
        &.{},
    );
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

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
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "f");

    _ = try tree.appendIdentifier(std.testing.allocator, "n");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .parameter, .{}, node.none_data);

    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNodeWithBlocks(
        std.testing.allocator,
        .function,
        .{ .is_public = true },
        node.none_data,
        &.{ 1, 0 },
    );
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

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
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "f");

    _ = try tree.appendNone(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, node.none_data);
    _ = try tree.appendNodeWithBlocks(
        std.testing.allocator,
        .ifStatement,
        .{},
        node.none_data,
        &.{1},
    );
    _ = try tree.appendNodeWithBlocks(
        std.testing.allocator,
        .elseStatement,
        .{},
        node.none_data,
        &.{0},
    );

    _ = try tree.appendNodeWithBlocks(
        std.testing.allocator,
        .function,
        .{},
        node.none_data,
        &.{ 0, 2 },
    );
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

    try tree.validate();

    try std.testing.expectEqualSlices(
        node.BlockSize,
        &.{ 1, 0, 2, 0, 1 },
        tree.blockSizes(),
    );
}

test "validation rejects incomplete nodes" {
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(node.Operator.add));

    try std.testing.expectError(error.InvalidTree, tree.validate());
}

test "validation rejects block count mismatch" {
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try std.testing.expectError(
        error.InvalidBlockCount,
        tree.appendNodeWithBlocks(
            std.testing.allocator,
            .function,
            .{},
            node.none_data,
            &.{},
        ),
    );
}

test "interning deduplicates values" {
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    const a = try tree.internIdentifier(std.testing.allocator, "name");
    const b = try tree.internIdentifier(std.testing.allocator, "name");
    const c = try tree.internIdentifier(std.testing.allocator, "other");

    try std.testing.expectEqual(a, b);
    try std.testing.expect(a != c);
    try std.testing.expectEqualStrings("name", tree.identifierValue(a));
    try std.testing.expectEqualStrings("other", tree.identifierValue(c));
}

test "decode reconstructs block children" {
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendIdentifier(std.testing.allocator, "b");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(node.Operator.add));
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

    var decoded = try tree.decode(std.testing.allocator);
    defer decoded.deinit(std.testing.allocator);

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
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    const source = "alpha beta";
    try tree.enableSpanTape(std.testing.allocator, source);

    tree.current_span = .{ .start = 0, .end = 5 };
    const first = try tree.appendIdentifier(std.testing.allocator, "alpha");
    try std.testing.expectEqualStrings("alpha", tree.textAt(first).?);
    try std.testing.expectEqual(Span{ .start = 0, .end = 5 }, tree.spanAt(first));

    _ = try tree.appendNone(std.testing.allocator);
    try std.testing.expect(tree.spanAt(first).hasSource());
    try std.testing.expect(tree.textAt(first + 1) == null);

    tree.current_span = .{ .start = 6, .end = 10 };
    _ = try tree.appendIdentifier(std.testing.allocator, "beta");
    const second = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{3});
    try std.testing.expectEqualStrings("beta", tree.textAt(second - 1).?);

    try tree.validate();
    try std.testing.expectEqual(tree.nodeCount(), tree.spanTape().?.len());
}

test "span tape tracks zero for synthetic nodes behind existing nodes" {
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendNone(std.testing.allocator);

    try tree.enableSpanTape(std.testing.allocator, "ab");
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{2});
    try tree.validate();

    try std.testing.expectEqual(@as(usize, 3), tree.spanTape().?.len());
    try std.testing.expect(!tree.spanAt(0).hasSource());
    try std.testing.expect(!tree.spanAt(1).hasSource());
    try std.testing.expect(!tree.spanAt(2).hasSource());
}

test "spanAt and textAt are inert when the tape is disabled" {
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    const id = try tree.appendIdentifier(std.testing.allocator, "a");
    try std.testing.expect(tree.spanTape() == null);
    try std.testing.expectEqual(Span.zero, tree.spanAt(id));
    try std.testing.expect(tree.textAt(id) == null);
}

test "enableSpanTape rejects a second tape" {
    var tree = Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try tree.enableSpanTape(std.testing.allocator, "a");
    try std.testing.expectError(error.SpanTapeAlreadyEnabled, tree.enableSpanTape(std.testing.allocator, "a"));
}
