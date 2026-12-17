const std = @import("std");
const dfg_node = @import("node.zig");
const dfg_mod = @import("root.zig");

const Dfg = dfg_mod.Dfg;
const Id = dfg_mod.Id;
const Op = dfg_node.Op;

/// A lazily-built flat operand index over a Dfg.
///
/// The Dfg itself stores operands as a compressed bit tape plus an explicit
/// palette. This index resolves them into CSR form for analyses that need
/// random access to a value's inputs or use counts.
pub const Index = struct {
    dfg: *const Dfg,

    offsets: []u32,
    operands: []Id,
    use_counts: []u32,

    pub fn init(allocator: std.mem.Allocator, dfg: *const Dfg) !Index {
        try dfg.validate();

        const value_count = dfg.valueCount();
        const offsets = try allocator.alloc(u32, value_count + 1);
        errdefer allocator.free(offsets);
        const use_counts = try allocator.alloc(u32, value_count);
        errdefer allocator.free(use_counts);
        @memset(use_counts, 0);

        var operands = std.ArrayList(Id).empty;
        errdefer operands.deinit(allocator);

        var function_index: usize = 0;
        while (function_index < dfg.functionCount()) : (function_index += 1) {
            var decoded = try dfg.decodeFunction(allocator, function_index);
            defer decoded.deinit(allocator);

            for (decoded.values) |value| {
                offsets[value.id] = @intCast(operands.items.len);
                for (value.operands) |operand| {
                    if (operand < value_count) use_counts[operand] += 1;
                    try operands.append(allocator, operand);
                }
            }
        }

        offsets[value_count] = @intCast(operands.items.len);

        return .{
            .dfg = dfg,
            .offsets = offsets,
            .operands = try operands.toOwnedSlice(allocator),
            .use_counts = use_counts,
        };
    }

    pub fn deinit(self: *Index, allocator: std.mem.Allocator) void {
        allocator.free(self.offsets);
        allocator.free(self.operands);
        allocator.free(self.use_counts);
        self.* = undefined;
    }

    pub fn operandsOf(self: *const Index, id: Id) []const Id {
        if (id >= self.dfg.valueCount()) return &.{};
        return self.operands[self.offsets[id]..self.offsets[id + 1]];
    }

    pub fn useCount(self: *const Index, id: Id) u32 {
        if (id >= self.dfg.valueCount()) return 0;
        return self.use_counts[id];
    }
};

pub const UnusedReport = struct {
    values: []Id,

    pub fn deinit(self: *UnusedReport, allocator: std.mem.Allocator) void {
        allocator.free(self.values);
        self.* = undefined;
    }

    pub fn count(self: *const UnusedReport) usize {
        return self.values.len;
    }
};

fn isTerminator(op: Op) bool {
    return switch (op) {
        .return_, .store, .store_ref => true,
        else => false,
    };
}

/// Return values that no other value reads.
pub fn unusedValues(allocator: std.mem.Allocator, index: *const Index) !UnusedReport {
    var values = std.ArrayList(Id).empty;
    errdefer values.deinit(allocator);

    var id: Id = 0;
    while (id < index.dfg.valueCount()) : (id += 1) {
        if (index.useCount(id) != 0) continue;
        if (isTerminator(index.dfg.opAt(id))) continue;
        try values.append(allocator, id);
    }

    return .{
        .values = try values.toOwnedSlice(allocator),
    };
}

test "operand index resolves implicit and explicit operands" {
    const bonsai = @import("../ast/bonsai.zig");
    const cfg_mod = @import("../cfg/root.zig");
    const ast = @import("../ast/node.zig");

    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendIdentifier(std.testing.allocator, "b");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(ast.Operator.add));
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, ast.none_data, &.{1});

    var graph = cfg_mod.Cfg.init(&tree);
    defer graph.deinit(std.testing.allocator);

    var dfg = Dfg.init(&tree, &graph);
    defer dfg.deinit(std.testing.allocator);

    const unused_leaf = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 0, 0);
    const a = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 0, 0);
    const b = try dfg.appendLeaf(std.testing.allocator, .external, .{}, 1, 1);
    const sum = try dfg.appendValue(std.testing.allocator, .binary, .{}, @backingInt(ast.Operator.add), 2, &.{
        .{ .value = b, .implicit = true },
        .{ .value = a, .implicit = true },
    });
    const ret = try dfg.appendValue(std.testing.allocator, .return_, .{}, dfg_node.none_data, 3, &.{
        .{ .value = sum, .implicit = true },
    });

    try dfg.functions.append(std.testing.allocator, .{
        .ast = 3,
        .name = ast.none,
        .value_start = 0,
        .value_end = @intCast(dfg.values.len),
        .operand_bits_start = 0,
        .explicit_operands_start = 0,
        .operand_sizes_start = 0,
        .entry = a,
    });

    try dfg.validate();

    var index = try Index.init(std.testing.allocator, &dfg);
    defer index.deinit(std.testing.allocator);

    try std.testing.expectEqualSlices(Id, &.{ b, a }, index.operandsOf(sum));
    try std.testing.expectEqual(@as(u32, 1), index.useCount(a));
    try std.testing.expectEqual(@as(u32, 1), index.useCount(b));
    try std.testing.expectEqual(@as(u32, 1), index.useCount(sum));
    try std.testing.expectEqual(@as(u32, 0), index.useCount(ret));

    var unused = try unusedValues(std.testing.allocator, &index);
    defer unused.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), unused.count());
    try std.testing.expectEqual(unused_leaf, unused.values[0]);
}

pub const VariableKind = enum {
    parameter,
    local,
};

pub const UnusedVariable = struct {
    function: usize,
    value: Id,
    symbol: u32,
    kind: VariableKind,
    origin: u32,
};

pub const UnusedVariablesReport = struct {
    variables: []UnusedVariable,

    pub fn deinit(self: *UnusedVariablesReport, allocator: std.mem.Allocator) void {
        allocator.free(self.variables);
        self.* = undefined;
    }

    pub fn count(self: *const UnusedVariablesReport) usize {
        return self.variables.len;
    }
};

/// Find local declarations whose symbol is never read.
///
/// Phi inputs are merges rather than reads. A variable that is only merged but
/// never consumed after the join is therefore still reported as unused.
pub fn unusedVariables(
    allocator: std.mem.Allocator,
    index: *const Index,
) !UnusedVariablesReport {
    const dfg = index.dfg;
    const tree = dfg.bonsai;

    const symbol_count = tree.identifierCount();
    const declared = try allocator.alloc(bool, symbol_count);
    defer allocator.free(declared);
    const read = try allocator.alloc(bool, symbol_count);
    defer allocator.free(read);

    var output = std.ArrayList(UnusedVariable).empty;
    errdefer output.deinit(allocator);

    var declarations = std.ArrayList(UnusedVariable).empty;
    defer declarations.deinit(allocator);

    for (dfg.functions.items, 0..) |function, function_index| {
        if (tree.kindAt(function.ast) == .root) continue;

        @memset(declared, false);
        @memset(read, false);
        declarations.clearRetainingCapacity();

        var id = function.value_start;
        while (id < function.value_end) : (id += 1) {
            const value = dfg.get(id);
            const kind: VariableKind = switch (value.op) {
                .parameter => .parameter,
                .store => blk: {
                    if (!value.flags.is_declaration) continue;
                    break :blk .local;
                },
                else => continue,
            };
            if (value.data == dfg_node.none_data) continue;
            declared[value.data] = true;
            try declarations.append(allocator, .{
                .function = function_index,
                .value = id,
                .symbol = value.data,
                .kind = kind,
                .origin = value.origin,
            });
        }

        id = function.value_start;
        while (id < function.value_end) : (id += 1) {
            const consumer = dfg.get(id);
            if (consumer.op == .phi) continue;

            for (index.operandsOf(id)) |operand| {
                if (operand < function.value_start or operand >= function.value_end) continue;

                const target = dfg.get(operand);
                switch (target.op) {
                    .parameter, .store, .phi => {
                        if (target.data != dfg_node.none_data and target.data < symbol_count) {
                            read[target.data] = true;
                        }
                    },
                    else => {},
                }
            }
        }

        for (declarations.items) |declaration| {
            if (read[declaration.symbol]) continue;
            const name = tree.identifierValue(declaration.symbol);
            if (std.mem.eql(u8, name, "_")) continue;
            try output.append(allocator, declaration);
        }
    }

    return .{
        .variables = try output.toOwnedSlice(allocator),
    };
}
