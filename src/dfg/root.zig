const std = @import("std");
const node = @import("../ast/node.zig");
const bonsai = @import("../ast/bonsai.zig");
const cfg_mod = @import("../cfg/root.zig");
const dfg_node = @import("node.zig");

pub const Id = dfg_node.Id;
pub const Op = dfg_node.Op;
pub const Value = dfg_node.Value;
pub const Shape = dfg_node.Shape;
pub const FunctionRange = dfg_node.FunctionRange;
pub const LiteralKind = dfg_node.LiteralKind;
pub const none = dfg_node.none;
pub const none_data = dfg_node.none_data;

/// One operand slot in canonical (stack-pop) order.
pub const Operand = struct {
    value: Id,
    implicit: bool,
};

const BitTape = struct {
    bytes: std.ArrayList(u8) = .empty,
    len: usize = 0,

    fn deinit(self: *BitTape, gpa: std.mem.Allocator) void {
        self.bytes.deinit(gpa);
        self.* = undefined;
    }

    fn append(self: *BitTape, gpa: std.mem.Allocator, value: bool) !void {
        const byte_index = self.len / 8;
        if (byte_index == self.bytes.items.len) {
            try self.bytes.append(gpa, 0);
        }
        if (value) {
            self.bytes.items[byte_index] |= @as(u8, 1) << @intCast(self.len % 8);
        }
        self.len += 1;
    }

    fn get(self: *const BitTape, index: usize) bool {
        return (self.bytes.items[index / 8] & (@as(u8, 1) << @intCast(index % 8))) != 0;
    }
};

/// A compact SSA-lite data-flow tape.
///
/// Values are stored in post-order. Fixed operands are resolved from the value
/// stack when their bit is set, otherwise from `explicit_operands`. Variadic
/// operand counts live in `operand_sizes` in value order. No parent, child, or
/// use links are stored.
pub const Dfg = struct {
    bonsai: *const bonsai.Bonsai,
    cfg: *const cfg_mod.Cfg,

    values: std.MultiArrayList(Value) = .empty,
    operand_bits: BitTape = .{},
    explicit_operands: std.ArrayList(Id) = .empty,
    operand_sizes: std.ArrayList(u32) = .empty,
    functions: std.ArrayList(FunctionRange) = .empty,

    pub const Error = error{
        OutOfMemory,
        TooManyValues,
        TooManyOperands,
        InvalidShape,
        InvalidOperandCount,
    };

    pub const ValidateError = error{
        OrphanValues,
        InvalidFunction,
        InvalidValue,
        InvalidData,
        InvalidOrigin,
        InvalidOperand,
        InvalidOperandCount,
        OperandUnderflow,
        InvalidOperandBits,
        InvalidExplicitOperands,
        InvalidOperandSizes,
    };

    pub fn init(
        tree: *const bonsai.Bonsai,
        graph: *const cfg_mod.Cfg,
    ) Dfg {
        return .{
            .bonsai = tree,
            .cfg = graph,
        };
    }

    pub fn deinit(self: *Dfg, allocator: std.mem.Allocator) void {
        self.values.deinit(allocator);
        self.operand_bits.deinit(allocator);
        self.explicit_operands.deinit(allocator);
        self.operand_sizes.deinit(allocator);
        self.functions.deinit(allocator);
        self.* = undefined;
    }

    pub fn valueCount(self: *const Dfg) usize {
        return self.values.len;
    }

    pub fn functionCount(self: *const Dfg) usize {
        return self.functions.items.len;
    }

    pub fn operandCount(self: *const Dfg) usize {
        return self.operand_bits.len;
    }

    pub fn operandSizeCount(self: *const Dfg) usize {
        return self.operand_sizes.items.len;
    }

    pub fn explicitOperandCount(self: *const Dfg) usize {
        return self.explicit_operands.items.len;
    }

    pub fn opAt(self: *const Dfg, id: Id) Op {
        return self.values.items(.op)[id];
    }

    pub fn dataAt(self: *const Dfg, id: Id) u32 {
        return self.values.items(.data)[id];
    }

    pub fn flagsAt(self: *const Dfg, id: Id) dfg_node.Flags {
        return self.values.items(.flags)[id];
    }

    pub fn originAt(self: *const Dfg, id: Id) u32 {
        return self.values.items(.origin)[id];
    }

    pub fn get(self: *const Dfg, id: Id) Value {
        return self.values.get(id);
    }

    /// Append a value after its operands.
    ///
    /// `operands` must be in canonical stack-pop order (right-to-left for
    /// fixed slots, last-to-first for variadic slots). Implicit operands are
    /// recovered by popping the value stack during decode; explicit operands
    /// are stored in `explicit_operands`.
    pub fn appendValue(
        self: *Dfg,
        allocator: std.mem.Allocator,
        op: Op,
        flags: dfg_node.Flags,
        data: u32,
        origin: u32,
        operands: []const Operand,
    ) !Id {
        const sh = dfg_node.shape(op);
        if (!sh.variadic and operands.len != sh.fixed) return error.InvalidOperandCount;
        if (sh.variadic and operands.len < sh.fixed) return error.InvalidOperandCount;

        const variadic_count: u32 = if (sh.variadic)
            std.math.cast(u32, operands.len - sh.fixed) orelse return error.TooManyOperands
        else
            0;

        try self.values.ensureUnusedCapacity(allocator, 1);
        if (sh.variadic) {
            try self.operand_sizes.append(allocator, variadic_count);
        }

        for (operands) |operand| {
            if (operand.value >= self.values.len and operand.value != none) {
                return error.InvalidOperand;
            }
            try self.operand_bits.append(allocator, operand.implicit);
            if (!operand.implicit) {
                try self.explicit_operands.append(allocator, operand.value);
            }
        }

        const id = std.math.cast(Id, self.values.len) orelse return error.TooManyValues;
        self.values.appendAssumeCapacity(.{
            .op = op,
            .flags = flags,
            .data = data,
            .origin = origin,
        });
        return id;
    }

    /// Append a value with no operands.
    pub fn appendLeaf(
        self: *Dfg,
        allocator: std.mem.Allocator,
        op: Op,
        flags: dfg_node.Flags,
        data: u32,
        origin: u32,
    ) !Id {
        return self.appendValue(allocator, op, flags, data, origin, &.{});
    }

    pub fn validate(self: *const Dfg) ValidateError!void {
        if (self.functions.items.len == 0) {
            if (self.values.len != 0 or
                self.operand_bits.len != 0 or
                self.explicit_operands.items.len != 0 or
                self.operand_sizes.items.len != 0)
            {
                return error.OrphanValues;
            }
            return;
        }

        var value_cursor: usize = 0;
        var bits_cursor: usize = 0;
        var explicit_cursor: usize = 0;
        var sizes_cursor: usize = 0;

        for (self.functions.items, 0..) |function, index| {
            if (function.value_start != value_cursor) return error.InvalidFunction;
            if (function.operand_bits_start != bits_cursor) return error.InvalidFunction;
            if (function.explicit_operands_start != explicit_cursor) return error.InvalidFunction;
            if (function.operand_sizes_start != sizes_cursor) return error.InvalidFunction;
            if (function.value_end < function.value_start) return error.InvalidFunction;
            if (function.name != node.none and function.name >= self.bonsai.nodeCount()) {
                return error.InvalidFunction;
            }
            if (function.ast >= self.bonsai.nodeCount()) return error.InvalidFunction;

            const end = function.value_end;
            if (function.entry != none and
                (function.entry < function.value_start or function.entry >= end))
            {
                return error.InvalidFunction;
            }

            var stack_len: usize = 0;
            var value_id = function.value_start;
            while (value_id < end) : (value_id += 1) {
                const value = self.values.get(value_id);
                try self.validateValue(value);

                const sh = dfg_node.shape(value.op);
                var operand_count: usize = sh.fixed;
                if (sh.variadic) {
                    if (sizes_cursor >= self.operand_sizes.items.len) {
                        return error.InvalidOperandSizes;
                    }
                    operand_count += self.operand_sizes.items[sizes_cursor];
                    sizes_cursor += 1;
                }

                var operand_index: usize = 0;
                while (operand_index < operand_count) : (operand_index += 1) {
                    if (bits_cursor >= self.operand_bits.len) {
                        return error.InvalidOperandBits;
                    }
                    const implicit = self.operand_bits.get(bits_cursor);
                    bits_cursor += 1;

                    if (implicit) {
                        if (stack_len == 0) return error.OperandUnderflow;
                        stack_len -= 1;
                    } else {
                        if (explicit_cursor >= self.explicit_operands.items.len) {
                            return error.InvalidExplicitOperands;
                        }
                        const target = self.explicit_operands.items[explicit_cursor];
                        explicit_cursor += 1;
                        if (target >= self.values.len) return error.InvalidOperand;
                        if (value.op != .phi) {
                            if (target >= value_id) return error.InvalidOperand;
                        } else if (target < function.value_start or target >= end) {
                            return error.InvalidOperand;
                        }
                    }
                }

                stack_len += 1;
            }

            const next_value_start = if (index + 1 < self.functions.items.len)
                self.functions.items[index + 1].value_start
            else
                self.values.len;
            const next_bits_start = if (index + 1 < self.functions.items.len)
                self.functions.items[index + 1].operand_bits_start
            else
                self.operand_bits.len;
            const next_explicit_start = if (index + 1 < self.functions.items.len)
                self.functions.items[index + 1].explicit_operands_start
            else
                self.explicit_operands.items.len;
            const next_sizes_start = if (index + 1 < self.functions.items.len)
                self.functions.items[index + 1].operand_sizes_start
            else
                self.operand_sizes.items.len;

            if (end != next_value_start) return error.InvalidFunction;
            if (bits_cursor != next_bits_start) return error.InvalidOperandBits;
            if (explicit_cursor != next_explicit_start) return error.InvalidExplicitOperands;
            if (sizes_cursor != next_sizes_start) return error.InvalidOperandSizes;

            value_cursor = end;
        }

        if (value_cursor != self.values.len) return error.OrphanValues;
        if (bits_cursor != self.operand_bits.len) return error.InvalidOperandBits;
        if (explicit_cursor != self.explicit_operands.items.len) return error.InvalidExplicitOperands;
        if (sizes_cursor != self.operand_sizes.items.len) return error.InvalidOperandSizes;
    }

    fn validateValue(self: *const Dfg, value: Value) ValidateError!void {
        if (value.origin != node.none and value.origin >= self.bonsai.nodeCount()) {
            return error.InvalidOrigin;
        }

        switch (value.op) {
            .parameter, .store, .external, .phi => {
                if (value.data == none_data) return error.InvalidData;
                if (value.data >= self.bonsai.identifierCount()) return error.InvalidData;
            },
            .constant => {
                switch (value.flags.literal_kind) {
                    .none => return error.InvalidData,
                    .bool_ => if (value.data > 1) return error.InvalidData,
                    .number => if (value.data >= self.bonsai.numberLiteralCount()) return error.InvalidData,
                    .string, .char => if (value.data >= self.bonsai.stringLiteralCount()) return error.InvalidData,
                    .null, .other => {},
                }
            },
            .binary, .unary, .cast => {
                if (value.data != none_data and value.data >= node.operatorCount()) {
                    return error.InvalidData;
                }
            },
            else => {
                if (value.data != none_data) return error.InvalidData;
            },
        }
    }

    pub const MemoryReport = struct {
        value_bytes: usize,
        operand_bit_bytes: usize,
        explicit_operand_bytes: usize,
        operand_size_bytes: usize,
        function_bytes: usize,
        total_bytes: usize,
    };

    /// Report retained tape memory. Capacities are intentionally not included;
    /// this measures the live logical footprint of the compact arrays.
    pub fn memoryReport(self: *const Dfg) MemoryReport {
        const value_bytes = self.values.len * (@sizeOf(Op) +
            @sizeOf(dfg_node.Flags) +
            @sizeOf(u32) +
            @sizeOf(u32));
        const operand_bit_bytes = self.operand_bits.bytes.items.len;
        const explicit_operand_bytes = self.explicit_operands.items.len * @sizeOf(Id);
        const operand_size_bytes = self.operand_sizes.items.len * @sizeOf(u32);
        const function_bytes = self.functions.items.len * @sizeOf(FunctionRange);

        return .{
            .value_bytes = value_bytes,
            .operand_bit_bytes = operand_bit_bytes,
            .explicit_operand_bytes = explicit_operand_bytes,
            .operand_size_bytes = operand_size_bytes,
            .function_bytes = function_bytes,
            .total_bytes = value_bytes +
                operand_bit_bytes +
                explicit_operand_bytes +
                operand_size_bytes +
                function_bytes,
        };
    }

    pub const DecodedValue = struct {
        id: Id,
        operands: []Id,
    };

    pub const DecodedFunction = struct {
        values: []DecodedValue,

        pub fn deinit(self: *DecodedFunction, allocator: std.mem.Allocator) void {
            for (self.values) |value| allocator.free(value.operands);
            allocator.free(self.values);
            self.* = undefined;
        }
    };

    /// Materialize one function's operand lists.
    ///
    /// This is a temporary view; the Dfg itself stores no resolved edges.
    pub fn decodeFunction(
        self: *const Dfg,
        allocator: std.mem.Allocator,
        function_index: usize,
    ) !DecodedFunction {
        const function = self.functions.items[function_index];

        var stack = std.ArrayList(Id).empty;
        defer stack.deinit(allocator);

        const count: usize = function.value_end - function.value_start;
        const values = try allocator.alloc(DecodedValue, count);
        errdefer allocator.free(values);
        var initialized: usize = 0;
        errdefer for (values[0..initialized]) |value| allocator.free(value.operands);

        var bits_cursor = function.operand_bits_start;
        var explicit_cursor = function.explicit_operands_start;
        var sizes_cursor = function.operand_sizes_start;

        for (values, 0..) |*decoded, offset| {
            const value_id: Id = function.value_start + @as(Id, @intCast(offset));
            const value = self.values.get(value_id);
            const sh = dfg_node.shape(value.op);

            var operand_count: usize = sh.fixed;
            if (sh.variadic) {
                operand_count += self.operand_sizes.items[sizes_cursor];
                sizes_cursor += 1;
            }

            {
                const operands = try allocator.alloc(Id, operand_count);
                errdefer allocator.free(operands);
                for (operands) |*operand| {
                    const implicit = self.operand_bits.get(bits_cursor);
                    bits_cursor += 1;
                    if (implicit) {
                        operand.* = stack.pop().?;
                    } else {
                        operand.* = self.explicit_operands.items[explicit_cursor];
                        explicit_cursor += 1;
                    }
                }

                decoded.* = .{ .id = value_id, .operands = operands };
                try stack.append(allocator, value_id);
                initialized += 1;
            }
        }

        return .{
            .values = values,
        };
    }
};

test "implicit operands reconstruct from the value stack" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendIdentifier(std.testing.allocator, "b");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(node.Operator.add));
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

    var graph = cfg_mod.Cfg.init(&tree);
    defer graph.deinit(std.testing.allocator);

    var dfg = Dfg.init(&tree, &graph);
    defer dfg.deinit(std.testing.allocator);

    const a = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 0, 0);
    const b = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 1, 1);
    const sum = try dfg.appendValue(std.testing.allocator, .binary, .{}, @backingInt(node.Operator.add), 2, &.{
        .{ .value = b, .implicit = true },
        .{ .value = a, .implicit = true },
    });

    try dfg.functions.append(std.testing.allocator, .{
        .ast = 3,
        .name = node.none,
        .value_start = 0,
        .value_end = @intCast(dfg.values.len),
        .operand_bits_start = 0,
        .explicit_operands_start = 0,
        .operand_sizes_start = 0,
        .entry = a,
    });

    try dfg.validate();
    try std.testing.expectEqual(@as(usize, 3), dfg.valueCount());
    try std.testing.expectEqual(@as(usize, 2), dfg.operandCount());

    var decoded = try dfg.decodeFunction(std.testing.allocator, 0);
    defer decoded.deinit(std.testing.allocator);

    try std.testing.expectEqual(sum, decoded.values[2].id);
    try std.testing.expectEqualSlices(Id, &.{ b, a }, decoded.values[2].operands);
}

test "explicit operands stay off the value stack" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNode(std.testing.allocator, .unaryExpression, .{}, @backingInt(node.Operator.negate));
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

    var graph = cfg_mod.Cfg.init(&tree);
    defer graph.deinit(std.testing.allocator);

    var dfg = Dfg.init(&tree, &graph);
    defer dfg.deinit(std.testing.allocator);

    const x = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 0, 0);
    const neg = try dfg.appendValue(std.testing.allocator, .unary, .{}, @backingInt(node.Operator.negate), 1, &.{
        .{ .value = x, .implicit = false },
    });

    try dfg.functions.append(std.testing.allocator, .{
        .ast = 2,
        .name = node.none,
        .value_start = 0,
        .value_end = @intCast(dfg.values.len),
        .operand_bits_start = 0,
        .explicit_operands_start = 0,
        .operand_sizes_start = 0,
        .entry = x,
    });

    try dfg.validate();
    try std.testing.expectEqual(@as(usize, 1), dfg.explicitOperandCount());

    var decoded = try dfg.decodeFunction(std.testing.allocator, 0);
    defer decoded.deinit(std.testing.allocator);

    try std.testing.expectEqual(neg, decoded.values[1].id);
    try std.testing.expectEqualSlices(Id, &.{x}, decoded.values[1].operands);
}

test "variadic operands consume an operand size" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "f");
    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendIdentifier(std.testing.allocator, "b");
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .call, .{}, node.none_data, &.{2});
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

    var graph = cfg_mod.Cfg.init(&tree);
    defer graph.deinit(std.testing.allocator);

    var dfg = Dfg.init(&tree, &graph);
    defer dfg.deinit(std.testing.allocator);

    const callee = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 0, 0);
    const arg_a = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 1, 1);
    const arg_b = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 2, 2);
    const call = try dfg.appendValue(std.testing.allocator, .call, .{}, none_data, 3, &.{
        .{ .value = arg_b, .implicit = true },
        .{ .value = arg_a, .implicit = true },
        .{ .value = callee, .implicit = true },
    });

    try dfg.functions.append(std.testing.allocator, .{
        .ast = 4,
        .name = node.none,
        .value_start = 0,
        .value_end = @intCast(dfg.values.len),
        .operand_bits_start = 0,
        .explicit_operands_start = 0,
        .operand_sizes_start = 0,
        .entry = callee,
    });

    try dfg.validate();
    try std.testing.expectEqual(@as(usize, 1), dfg.operand_sizes.items.len);

    var decoded = try dfg.decodeFunction(std.testing.allocator, 0);
    defer decoded.deinit(std.testing.allocator);

    try std.testing.expectEqual(call, decoded.values[3].id);
    try std.testing.expectEqualSlices(Id, &.{ arg_b, arg_a, callee }, decoded.values[3].operands);
}
