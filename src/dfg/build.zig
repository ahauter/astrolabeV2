const std = @import("std");
const ast = @import("../ast/node.zig");
const bonsai = @import("../ast/bonsai.zig");
const cfg_mod = @import("../cfg/root.zig");
const cfg_node = @import("../cfg/node.zig");
const dfg_node = @import("node.zig");
const dfg_mod = @import("root.zig");

const Dfg = dfg_mod.Dfg;
const Id = dfg_mod.Id;
const Operand = dfg_mod.Operand;
const none = dfg_node.none;
const none_data = dfg_node.none_data;

const encoded_block_bit: u32 = 1 << 31;

fn encodeNode(id: ast.Id) u32 {
    return id;
}

fn encodeBlock(id: u32) u32 {
    return id | encoded_block_bit;
}

fn isBlockValue(value: u32) bool {
    return (value & encoded_block_bit) != 0;
}

fn asNodeValue(value: u32) ast.Id {
    return value & ~encoded_block_bit;
}

fn asBlockValue(value: u32) u32 {
    return value & ~encoded_block_bit;
}

/// A compact, temporary child index over the Bonsai tape.
///
/// This replaces the arena-heavy `cfg_ast.View` for Dfg construction. Node
/// children and block members are stored in flat u32 tapes, with the high bit
/// distinguishing block values from node values.
const TapeIndex = struct {
    tree: *const bonsai.Bonsai,

    node_child_start: []u32,
    node_children: []u32,

    block_owner: []ast.Id,
    block_start: []u32,
    block_len: []u32,
    block_values: []u32,

    root: u32,

    const Error = error{
        OutOfMemory,
        TooManyNodes,
        InvalidTree,
    };

    fn init(allocator: std.mem.Allocator, tree: *const bonsai.Bonsai) Error!TapeIndex {
        if (tree.nodeCount() >= encoded_block_bit) return error.TooManyNodes;
        if (tree.blockCount() >= encoded_block_bit) return error.TooManyNodes;

        const node_count = tree.nodeCount();
        const block_count = tree.blockCount();

        var total_children: usize = 0;
        var total_block_values: usize = 0;
        var i: usize = 0;
        while (i < node_count) : (i += 1) {
            const kind = tree.kindAt(@intCast(i));
            total_children += ast.shape(kind).arity;
        }
        for (tree.blockSizes()) |size| total_block_values += size;

        const node_child_start = try allocator.alloc(u32, node_count);
        errdefer allocator.free(node_child_start);
        const node_children = try allocator.alloc(u32, total_children);
        errdefer allocator.free(node_children);

        const block_owner = try allocator.alloc(ast.Id, block_count);
        errdefer allocator.free(block_owner);
        const block_start = try allocator.alloc(u32, block_count);
        errdefer allocator.free(block_start);
        const block_len = try allocator.alloc(u32, block_count);
        errdefer allocator.free(block_len);
        const block_values = try allocator.alloc(u32, total_block_values);
        errdefer allocator.free(block_values);

        var stack = std.ArrayList(u32).empty;
        defer stack.deinit(allocator);

        var child_cursor: usize = 0;
        var block_cursor: usize = 0;
        var block_value_cursor: usize = 0;

        i = 0;
        while (i < node_count) : (i += 1) {
            const node_id: ast.Id = @intCast(i);
            const kind = tree.kindAt(node_id);
            const shape = ast.shape(kind);

            node_child_start[i] = @intCast(child_cursor);

            var slot: usize = shape.arity;
            while (slot > 0) {
                slot -= 1;
                var child_value: u32 = undefined;

                if (ast.hasBlockSlot(kind, slot)) {
                    if (block_cursor >= block_count) return error.InvalidTree;
                    const block_id: u32 = @intCast(block_cursor);
                    block_cursor += 1;

                    const size: usize = tree.blockSizes()[block_id];
                    if (size > stack.items.len) return error.InvalidTree;
                    if (block_value_cursor + size > block_values.len) return error.InvalidTree;

                    const start = block_value_cursor;
                    const stack_start = stack.items.len - size;
                    @memcpy(block_values[start .. start + size], stack.items[stack_start..]);
                    stack.shrinkRetainingCapacity(stack_start);

                    block_owner[block_id] = node_id;
                    block_start[block_id] = @intCast(start);
                    block_len[block_id] = @intCast(size);
                    block_value_cursor += size;

                    child_value = encodeBlock(block_id);
                } else {
                    child_value = stack.pop() orelse return error.InvalidTree;
                }

                node_children[child_cursor + slot] = child_value;
            }

            child_cursor += shape.arity;
            try stack.append(allocator, encodeNode(node_id));
        }

        if (block_cursor != block_count) return error.InvalidTree;
        if (block_value_cursor != block_values.len) return error.InvalidTree;
        if (child_cursor != node_children.len) return error.InvalidTree;
        if (stack.items.len != 1) return error.InvalidTree;

        return .{
            .tree = tree,
            .node_child_start = node_child_start,
            .node_children = node_children,
            .block_owner = block_owner,
            .block_start = block_start,
            .block_len = block_len,
            .block_values = block_values,
            .root = stack.items[0],
        };
    }

    fn deinit(self: *TapeIndex, allocator: std.mem.Allocator) void {
        allocator.free(self.node_child_start);
        allocator.free(self.node_children);
        allocator.free(self.block_owner);
        allocator.free(self.block_start);
        allocator.free(self.block_len);
        allocator.free(self.block_values);
        self.* = undefined;
    }

    fn child(self: *const TapeIndex, id: ast.Id, slot: usize) ?u32 {
        const kind = self.tree.kindAt(id);
        const shape = ast.shape(kind);
        if (slot >= shape.arity) return null;
        return self.node_children[self.node_child_start[id] + slot];
    }

    fn childNode(self: *const TapeIndex, id: ast.Id, slot: usize) ?ast.Id {
        const value = self.child(id, slot) orelse return null;
        if (isBlockValue(value)) return null;
        return asNodeValue(value);
    }

    fn childBlock(self: *const TapeIndex, id: ast.Id, slot: usize) ?u32 {
        const value = self.child(id, slot) orelse return null;
        if (!isBlockValue(value)) return null;
        return asBlockValue(value);
    }

    fn blockValues(self: *const TapeIndex, block_id: u32) []const u32 {
        const start: usize = self.block_start[block_id];
        const len: usize = self.block_len[block_id];
        return self.block_values[start .. start + len];
    }
};

const JournalEntry = struct {
    symbol: u32,
    old: Id,
    old_depth: u16,
};

const Change = struct {
    symbol: u32,
    value: Id,
};

const LoopPhi = struct {
    symbol: u32,
    value: Ref,
    initial: Id,
    latch_index: usize,
};

const Ref = struct {
    id: Id,
    fresh: bool,
};

const Builder = struct {
    tree: *const bonsai.Bonsai,
    cfg: *const cfg_mod.Cfg,
    index: TapeIndex,
    dfg: Dfg,

    env: []Id,
    decl_depth: []u16,
    scope_depth: u16 = 0,
    journal: std.ArrayList(JournalEntry) = .empty,
    stack: std.ArrayList(Id) = .empty,
    operands: std.ArrayList(Operand) = .empty,

    has_goto: bool = false,

    const Error = anyerror;

    fn init(
        allocator: std.mem.Allocator,
        tree: *const bonsai.Bonsai,
        cfg: *const cfg_mod.Cfg,
    ) !Builder {
        var index = try TapeIndex.init(allocator, tree);
        errdefer index.deinit(allocator);

        const env = try allocator.alloc(Id, tree.identifierCount());
        errdefer allocator.free(env);
        @memset(env, none);

        const decl_depth = try allocator.alloc(u16, tree.identifierCount());
        errdefer allocator.free(decl_depth);
        @memset(decl_depth, 0);

        return Builder{
            .tree = tree,
            .cfg = cfg,
            .index = index,
            .dfg = Dfg.init(tree, cfg),
            .env = env,
            .decl_depth = decl_depth,
        };
    }

    fn deinitScratch(self: *Builder, allocator: std.mem.Allocator) void {
        allocator.free(self.env);
        allocator.free(self.decl_depth);
        self.journal.deinit(allocator);
        self.stack.deinit(allocator);
        self.operands.deinit(allocator);
        self.index.deinit(allocator);
    }

    fn deinit(self: *Builder, allocator: std.mem.Allocator) void {
        self.deinitScratch(allocator);
        self.dfg.deinit(allocator);
    }

    fn run(self: *Builder, allocator: std.mem.Allocator) !void {
        for (self.cfg.functions.items) |function| {
            try self.buildFunction(allocator, function);
        }
    }

    fn buildFunction(self: *Builder, allocator: std.mem.Allocator, function: cfg_node.FunctionRange) !void {
        const value_start = self.dfg.valueCount();
        const bits_start = self.dfg.operandCount();
        const explicit_start = self.dfg.explicitOperandCount();
        const sizes_start = self.dfg.operandSizeCount();

        @memset(self.env, none);
        @memset(self.decl_depth, 0);
        self.scope_depth = 0;
        self.journal.clearRetainingCapacity();
        self.stack.clearRetainingCapacity();
        self.has_goto = false;

        const kind = self.tree.kindAt(function.ast);
        var body_block: ?u32 = null;

        switch (kind) {
            .root => {
                body_block = self.index.childBlock(function.ast, 0);
            },
            .function => {
                if (self.index.childBlock(function.ast, 1)) |params| {
                    try self.bindParameters(allocator, params);
                }
                body_block = self.index.childBlock(function.ast, 3);
            },
            .lambda => {
                if (self.index.childBlock(function.ast, 0)) |params| {
                    try self.bindParameters(allocator, params);
                }
                body_block = self.index.childBlock(function.ast, 1);
            },
            else => {
                const entry_edges = self.cfg.successorsOf(function.entry);
                if (entry_edges.len > 0) {
                    const ref = self.cfg.blockRef(entry_edges[0]);
                    if (ref.block != cfg_node.none_block and
                        self.index.block_owner[ref.block] == ref.node)
                    {
                        body_block = ref.block;
                    }
                }
            },
        }

        if (body_block) |block| {
            try self.lowerBlock(allocator, block);
        }

        const entry: Id = if (self.dfg.valueCount() > value_start)
            @intCast(value_start)
        else
            none;

        try self.dfg.functions.append(allocator, .{
            .ast = function.ast,
            .name = function.name,
            .value_start = @intCast(value_start),
            .value_end = @intCast(self.dfg.valueCount()),
            .operand_bits_start = bits_start,
            .explicit_operands_start = explicit_start,
            .operand_sizes_start = sizes_start,
            .entry = entry,
            .has_goto = self.has_goto,
        });
    }

    fn bindParameters(self: *Builder, allocator: std.mem.Allocator, block_id: u32) !void {
        for (self.index.blockValues(block_id)) |value| {
            if (isBlockValue(value)) continue;
            const id = asNodeValue(value);
            if (self.tree.kindAt(id) != .parameter) continue;

            const name = self.index.childNode(id, 0) orelse continue;
            const name_kind = self.tree.kindAt(name);
            if (name_kind != .identifier and name_kind != .typeIdentifier) continue;

            const symbol = self.tree.dataAt(name);
            const parameter = try self.emitLeaf(allocator, .parameter, .{}, symbol, id);
            try self.bind(allocator, symbol, parameter.id, true);
        }
    }

    fn lowerBlock(self: *Builder, allocator: std.mem.Allocator, block_id: u32) Error!void {
        const values = self.index.blockValues(block_id);
        var member: usize = 0;
        while (member < values.len) : (member += 1) {
            const value = values[member];
            if (isBlockValue(value)) continue;
            const id = asNodeValue(value);
            if (self.tree.kindAt(id) == .ifStatement) {
                const consumed = try self.lowerIf(allocator, id, values, member);
                member += consumed - 1;
            } else {
                try self.lowerStatement(allocator, id);
            }
        }
    }

    fn lowerStatement(self: *Builder, allocator: std.mem.Allocator, id: ast.Id) Error!void {
        const kind = self.tree.kindAt(id);
        switch (kind) {
            .root, .none, .comment => {},

            .function,
            .lambda,
            .classDeclaration,
            .structDeclaration,
            .enumDeclaration,
            .interfaceDeclaration,
            .traitDeclaration,
            .importDeclaration,
            .typeAlias,
            => {},

            .assignment => {
                _ = try self.lowerAssignment(allocator, id);
            },
            .variableDeclaration => {
                _ = try self.lowerVarDecl(allocator, id);
            },
            .returnStatement, .yieldStatement, .throwStatement => {
                const value = try self.lowerChildExpr(allocator, id, 0);
                _ = try self.emit(allocator, .return_, .{}, none_data, id, &.{value});
            },
            .blockStatement => {
                if (self.index.childBlock(id, 0)) |block| try self.lowerBlock(allocator, block);
            },
            .labeledStatement => {
                if (self.index.childBlock(id, 1)) |block| try self.lowerBlock(allocator, block);
            },
            .gotoStatement => {
                self.has_goto = true;
            },
            .breakStatement, .continueStatement, .fallthroughStatement, .label => {},
            .elseStatement => {
                if (self.index.childBlock(id, 0)) |block| try self.lowerBlock(allocator, block);
            },
            .whileLoop, .doWhileLoop, .forLoop, .forEachLoop, .loop => {
                try self.lowerLoop(allocator, id, kind);
            },
            .switchStatement => {
                try self.lowerSwitch(allocator, id);
            },
            .tryStatement => {
                try self.lowerTry(allocator, id);
            },
            .catchClause => {
                if (self.index.childBlock(id, 1)) |block| try self.lowerBlock(allocator, block);
            },
            else => {
                _ = try self.lowerExpr(allocator, id);
            },
        }
    }

    fn lowerExpr(self: *Builder, allocator: std.mem.Allocator, id: ast.Id) Error!Ref {
        const kind = self.tree.kindAt(id);
        return switch (kind) {
            .none => self.emitLeaf(allocator, .missing, .{}, none_data, id),
            .identifier, .typeIdentifier => self.readSymbol(allocator, id),

            .stringLiteral => self.emitLeaf(allocator, .constant, .{ .literal_kind = .string }, self.tree.dataAt(id), id),
            .charLiteral => self.emitLeaf(allocator, .constant, .{ .literal_kind = .char }, self.tree.dataAt(id), id),
            .numberLiteral => self.emitLeaf(allocator, .constant, .{ .literal_kind = .number }, self.tree.dataAt(id), id),
            .boolLiteral => self.emitLeaf(allocator, .constant, .{ .literal_kind = .bool_ }, self.tree.dataAt(id), id),
            .nullLiteral => self.emitLeaf(allocator, .constant, .{ .literal_kind = .null }, none_data, id),
            .iota => self.emitLeaf(allocator, .constant, .{ .literal_kind = .other }, none_data, id),
            .unknown => self.emitLeaf(allocator, .unknown, .{}, none_data, id),

            .binaryExpression => blk: {
                const left = try self.lowerChildExpr(allocator, id, 0);
                const right = try self.lowerChildExpr(allocator, id, 1);
                break :blk try self.emit(allocator, .binary, .{}, self.tree.dataAt(id), id, &.{ left, right });
            },
            .unaryExpression => blk: {
                const operand = try self.lowerChildExpr(allocator, id, 0);
                break :blk try self.emit(allocator, .unary, .{}, self.tree.dataAt(id), id, &.{operand});
            },
            .assignment => self.lowerAssignment(allocator, id),
            .variableDeclaration => self.lowerVarDecl(allocator, id),

            .call => self.lowerCall(allocator, id, false),
            .newExpression => self.lowerCall(allocator, id, true),

            .memberAccess => blk: {
                const object = try self.lowerChildExpr(allocator, id, 0);
                const property = try self.lowerProperty(allocator, id, 1);
                break :blk try self.emit(allocator, .member, .{}, none_data, id, &.{ object, property });
            },
            .indexAccess => blk: {
                const object = try self.lowerChildExpr(allocator, id, 0);
                const index = try self.lowerChildExpr(allocator, id, 1);
                break :blk try self.emit(allocator, .index, .{}, none_data, id, &.{ object, index });
            },
            .slice => blk: {
                var refs: [4]Ref = undefined;
                for (&refs, 0..) |*ref, slot| {
                    ref.* = try self.lowerChildExpr(allocator, id, slot);
                }
                break :blk try self.emit(allocator, .slice, .{}, none_data, id, &refs);
            },
            .conditionalExpression => blk: {
                const condition = try self.lowerChildExpr(allocator, id, 0);
                const then_value = try self.lowerChildExpr(allocator, id, 1);
                const else_value = try self.lowerChildExpr(allocator, id, 2);
                break :blk try self.emit(allocator, .select, .{}, none_data, id, &.{
                    condition,
                    then_value,
                    else_value,
                });
            },
            .castExpression => blk: {
                const operand = try self.lowerChildExpr(allocator, id, 0);
                break :blk try self.emit(allocator, .cast, .{}, none_data, id, &.{operand});
            },
            .awaitExpression => blk: {
                const operand = try self.lowerChildExpr(allocator, id, 0);
                break :blk try self.emit(allocator, .unary, .{}, none_data, id, &.{operand});
            },

            .arrayLiteral,
            .mapLiteral,
            .tupleLiteral,
            .setLiteral,
            => blk: {
                const refs = try self.collectBlockRefs(allocator, id, 0);
                defer allocator.free(refs);
                break :blk try self.emit(allocator, .aggregate, .{}, none_data, id, refs);
            },
            .keyValuePair => blk: {
                const key = try self.lowerChildExpr(allocator, id, 0);
                const value = try self.lowerChildExpr(allocator, id, 1);
                break :blk try self.emit(allocator, .aggregate, .{}, none_data, id, &.{ key, value });
            },
            .rangeExpression => blk: {
                const start = try self.lowerChildExpr(allocator, id, 0);
                const end = try self.lowerChildExpr(allocator, id, 1);
                break :blk try self.emit(allocator, .binary, .{}, none_data, id, &.{ start, end });
            },
            .spread => blk: {
                const operand = try self.lowerChildExpr(allocator, id, 0);
                break :blk try self.emit(allocator, .unary, .{}, none_data, id, &.{operand});
            },
            .compositeLiteral => blk: {
                const type_value = try self.lowerChildExpr(allocator, id, 0);
                const members = try self.collectBlockRefs(allocator, id, 1);
                defer allocator.free(members);
                const refs = try allocator.alloc(Ref, members.len + 1);
                defer allocator.free(refs);
                refs[0] = type_value;
                @memcpy(refs[1..], members);
                break :blk try self.emit(allocator, .aggregate, .{}, none_data, id, refs);
            },
            .blockExpression => blk: {
                if (self.index.childBlock(id, 0)) |block| try self.lowerBlock(allocator, block);
                break :blk try self.emitLeaf(allocator, .missing, .{}, none_data, id);
            },

            else => self.emitLeaf(allocator, .unknown, .{}, none_data, id),
        };
    }

    fn lowerCall(self: *Builder, allocator: std.mem.Allocator, id: ast.Id, is_new: bool) Error!Ref {
        _ = is_new;
        const args_slot: usize = 1;

        var refs = std.ArrayList(Ref).empty;
        defer refs.deinit(allocator);

        const callee = try self.lowerChildExpr(allocator, id, 0);
        try refs.append(allocator, callee);

        if (self.index.childBlock(id, args_slot)) |args| {
            for (self.index.blockValues(args)) |value| {
                if (isBlockValue(value)) {
                    try refs.append(allocator, try self.emitLeaf(allocator, .missing, .{}, none_data, id));
                } else {
                    try refs.append(allocator, try self.lowerExpr(allocator, asNodeValue(value)));
                }
            }
        }

        return self.emit(allocator, .call, .{}, none_data, id, refs.items);
    }

    fn lowerProperty(self: *Builder, allocator: std.mem.Allocator, id: ast.Id, slot: usize) Error!Ref {
        const value = self.index.child(id, slot) orelse
            return self.emitLeaf(allocator, .missing, .{}, none_data, id);
        if (isBlockValue(value)) return self.emitLeaf(allocator, .missing, .{}, none_data, id);

        const property = asNodeValue(value);
        const kind = self.tree.kindAt(property);
        if (kind == .identifier or kind == .typeIdentifier) {
            return self.emitLeaf(allocator, .external, .{}, self.tree.dataAt(property), property);
        }
        return self.lowerExpr(allocator, property);
    }

    fn lowerAssignment(self: *Builder, allocator: std.mem.Allocator, id: ast.Id) Error!Ref {
        const target_value = self.index.child(id, 0) orelse
            return self.emitLeaf(allocator, .missing, .{}, none_data, id);
        const value_value = self.index.child(id, 1) orelse
            return self.emitLeaf(allocator, .missing, .{}, none_data, id);

        const raw_operator = self.tree.dataAt(id);

        if (isBlockValue(target_value)) {
            const target = try self.lowerMaybeExpr(allocator, target_value, id);
            const value = try self.lowerMaybeExpr(allocator, value_value, id);
            return self.emit(allocator, .store_ref, .{}, none_data, id, &.{ target, value });
        }

        if (!isBlockValue(target_value)) {
            const target_id = asNodeValue(target_value);
            const target_kind = self.tree.kindAt(target_id);
            if (target_kind == .identifier or target_kind == .typeIdentifier) {
                const symbol = self.tree.dataAt(target_id);
                var rhs = try self.lowerMaybeExpr(allocator, value_value, id);

                if (raw_operator != none_data and
                    raw_operator != @backingInt(ast.Operator.assign))
                {
                    const old = try self.readSymbol(allocator, target_id);
                    rhs = try self.emit(allocator, .binary, .{}, raw_operator, id, &.{ old, rhs });
                }

                const store = try self.emit(allocator, .store, .{}, symbol, id, &.{rhs});
                try self.bind(allocator, symbol, store.id, false);
                return store;
            }
        }

        const target = try self.lowerExpr(allocator, asNodeValue(target_value));
        const value = try self.lowerMaybeExpr(allocator, value_value, id);
        return self.emit(allocator, .store_ref, .{}, none_data, id, &.{ target, value });
    }

    fn lowerVarDecl(self: *Builder, allocator: std.mem.Allocator, id: ast.Id) Error!Ref {
        const name_value = self.index.child(id, 0) orelse
            return self.emitLeaf(allocator, .missing, .{}, none_data, id);
        const value = self.index.child(id, 2) orelse
            return self.emitLeaf(allocator, .missing, .{}, none_data, id);

        const flags = self.tree.flagsAt(id);
        const store_flags = dfg_node.Flags{
            .is_const = flags.is_const,
            .is_declaration = true,
        };

        if (!isBlockValue(name_value)) {
            const name_id = asNodeValue(name_value);
            const name_kind = self.tree.kindAt(name_id);
            if (name_kind == .identifier or name_kind == .typeIdentifier) {
                const symbol = self.tree.dataAt(name_id);
                const rhs = try self.lowerMaybeExpr(allocator, value, id);
                const store = try self.emit(allocator, .store, store_flags, symbol, id, &.{rhs});
                try self.bind(allocator, symbol, store.id, true);
                return store;
            }
        }

        return self.lowerMaybeExpr(allocator, value, id);
    }

    fn lowerMaybeExpr(self: *Builder, allocator: std.mem.Allocator, value: u32, origin: ast.Id) Error!Ref {
        if (isBlockValue(value)) {
            try self.lowerBlock(allocator, asBlockValue(value));
            return self.emitLeaf(allocator, .missing, .{}, none_data, origin);
        }
        return self.lowerExpr(allocator, asNodeValue(value));
    }

    fn lowerChildExpr(self: *Builder, allocator: std.mem.Allocator, id: ast.Id, slot: usize) Error!Ref {
        const value = self.index.child(id, slot) orelse
            return self.emitLeaf(allocator, .missing, .{}, none_data, id);
        return self.lowerMaybeExpr(allocator, value, id);
    }

    fn collectBlockRefs(self: *Builder, allocator: std.mem.Allocator, id: ast.Id, slot: usize) Error![]Ref {
        const block = self.index.childBlock(id, slot) orelse
            return try allocator.alloc(Ref, 0);
        const values = self.index.blockValues(block);
        const refs = try allocator.alloc(Ref, values.len);
        errdefer allocator.free(refs);

        for (values, 0..) |value, index| {
            if (isBlockValue(value)) {
                try self.lowerBlock(allocator, asBlockValue(value));
                refs[index] = try self.emitLeaf(allocator, .missing, .{}, none_data, id);
            } else {
                refs[index] = try self.lowerExpr(allocator, asNodeValue(value));
            }
        }

        return refs;
    }

    fn readSymbol(self: *Builder, allocator: std.mem.Allocator, id: ast.Id) Error!Ref {
        const symbol = self.tree.dataAt(id);
        if (symbol != none_data and symbol < self.env.len and self.env[symbol] != none) {
            return .{ .id = self.env[symbol], .fresh = false };
        }
        return self.emitLeaf(allocator, .external, .{}, symbol, id);
    }

    fn bind(self: *Builder, allocator: std.mem.Allocator, symbol: u32, value: Id, declaration: bool) !void {
        if (symbol >= self.env.len) return;
        try self.journal.append(allocator, .{
            .symbol = symbol,
            .old = self.env[symbol],
            .old_depth = self.decl_depth[symbol],
        });
        if (declaration) self.decl_depth[symbol] = self.scope_depth;
        self.env[symbol] = value;
    }

    fn restore(self: *Builder, mark: usize) void {
        while (self.journal.items.len > mark) {
            const entry = self.journal.pop().?;
            self.env[entry.symbol] = entry.old;
            self.decl_depth[entry.symbol] = entry.old_depth;
        }
    }

    fn enterScope(self: *Builder) void {
        self.scope_depth +%= 1;
    }

    fn lowerIf(self: *Builder, allocator: std.mem.Allocator, id: ast.Id, values: []const u32, member: usize) Error!usize {
        _ = try self.lowerChildExpr(allocator, id, 0);

        const then_block = self.index.childBlock(id, 1);
        var else_block: ?u32 = null;
        var consumed: usize = 1;

        if (member + 1 < values.len) {
            const next = values[member + 1];
            if (!isBlockValue(next)) {
                const next_id = asNodeValue(next);
                if (self.tree.kindAt(next_id) == .elseStatement) {
                    else_block = self.index.childBlock(next_id, 0);
                    consumed = 2;
                }
            }
        }

        const outer_depth = self.scope_depth;
        const mark = self.journal.items.len;

        const then_changes = blk: {
            if (then_block) |block| {
                self.enterScope();
                try self.lowerBlock(allocator, block);
                break :blk try self.collectChanges(allocator, mark, outer_depth);
            }
            break :blk try allocator.alloc(Change, 0);
        };
        defer allocator.free(then_changes);

        self.restore(mark);
        self.scope_depth = outer_depth;

        const else_changes = blk: {
            if (else_block) |block| {
                self.enterScope();
                try self.lowerBlock(allocator, block);
                break :blk try self.collectChanges(allocator, mark, outer_depth);
            }
            break :blk try allocator.alloc(Change, 0);
        };
        defer allocator.free(else_changes);

        self.restore(mark);
        self.scope_depth = outer_depth;

        try self.mergeBranches(allocator, then_changes, else_changes, id);
        return consumed;
    }

    fn collectChanges(self: *Builder, allocator: std.mem.Allocator, mark: usize, outer_depth: u16) Error![]Change {
        const segment = self.journal.items[mark..];
        if (segment.len == 0) return allocator.alloc(Change, 0);

        var changes = std.ArrayList(Change).empty;
        errdefer changes.deinit(allocator);

        for (segment) |entry| {
            if (self.decl_depth[entry.symbol] > outer_depth) continue;

            var found = false;
            for (changes.items) |change| {
                if (change.symbol == entry.symbol) {
                    found = true;
                    break;
                }
            }
            if (found) continue;

            try changes.append(allocator, .{
                .symbol = entry.symbol,
                .value = self.env[entry.symbol],
            });
        }

        for (changes.items) |*change| {
            change.value = self.env[change.symbol];
        }

        return try changes.toOwnedSlice(allocator);
    }

    fn mergeBranches(
        self: *Builder,
        allocator: std.mem.Allocator,
        then_changes: []const Change,
        else_changes: []const Change,
        origin: ast.Id,
    ) Error!void {
        for (then_changes) |change| {
            const pre = self.env[change.symbol];
            const else_value = lookupChange(else_changes, change.symbol) orelse pre;
            try self.mergeSymbol(allocator, change.symbol, pre, change.value, else_value, origin);
        }

        for (else_changes) |change| {
            if (lookupChange(then_changes, change.symbol) != null) continue;
            const pre = self.env[change.symbol];
            try self.mergeSymbol(allocator, change.symbol, pre, pre, change.value, origin);
        }
    }

    fn mergeSymbol(
        self: *Builder,
        allocator: std.mem.Allocator,
        symbol: u32,
        pre: Id,
        then_value: Id,
        else_value: Id,
        origin: ast.Id,
    ) Error!void {
        if (then_value == else_value) {
            if (then_value != pre) try self.bind(allocator, symbol, then_value, false);
            return;
        }
        if (then_value == none or else_value == none) return;

        const phi = try self.emitPhi(allocator, symbol, origin, &.{ then_value, else_value });
        try self.bind(allocator, symbol, phi.id, false);
    }

    fn emitPhi(self: *Builder, allocator: std.mem.Allocator, symbol: u32, origin: ast.Id, inputs: []const Id) Error!Ref {
        const operands = try allocator.alloc(Operand, inputs.len);
        defer allocator.free(operands);
        for (inputs, 0..) |input, index| {
            operands[index] = .{ .value = input, .implicit = false };
        }

        const id = try self.dfg.appendValue(allocator, .phi, .{}, symbol, origin, operands);
        try self.stack.append(allocator, id);
        return .{ .id = id, .fresh = true };
    }

    fn beginLoopPhi(self: *Builder, allocator: std.mem.Allocator, symbol: u32, origin: ast.Id, initial: Id) Error!LoopPhi {
        const explicit_start = self.dfg.explicitOperandCount();
        const operands = [_]Operand{
            .{ .value = initial, .implicit = false },
            .{ .value = none, .implicit = false },
        };

        const id = try self.dfg.appendValue(allocator, .phi, .{}, symbol, origin, &operands);
        try self.stack.append(allocator, id);

        return .{
            .symbol = symbol,
            .value = .{ .id = id, .fresh = true },
            .initial = initial,
            .latch_index = explicit_start + 1,
        };
    }

    fn lowerLoop(self: *Builder, allocator: std.mem.Allocator, id: ast.Id, kind: ast.Kind) Error!void {
        const body_slot: usize = switch (kind) {
            .whileLoop => 1,
            .doWhileLoop => 0,
            .forLoop => 3,
            .forEachLoop => 2,
            .loop => 1,
            else => return,
        };
        const body = self.index.childBlock(id, body_slot) orelse return;

        if (kind == .forLoop) {
            if (self.index.child(id, 0)) |init_value| _ = try self.lowerMaybeExpr(allocator, init_value, id);
        }
        if (kind == .forEachLoop) {
            if (self.index.child(id, 1)) |iterable| _ = try self.lowerMaybeExpr(allocator, iterable, id);
        }

        var assigned = std.ArrayList(u32).empty;
        defer assigned.deinit(allocator);
        try self.collectLoopAssigned(allocator, id, kind, &assigned);

        var phis = std.ArrayList(LoopPhi).empty;
        defer phis.deinit(allocator);

        for (assigned.items) |symbol| {
            if (symbol >= self.env.len or self.env[symbol] == none) continue;
            const phi = try self.beginLoopPhi(allocator, symbol, id, self.env[symbol]);
            try phis.append(allocator, phi);
            try self.bind(allocator, symbol, phi.value.id, false);
        }

        const outer_depth = self.scope_depth;
        const body_mark = self.journal.items.len;
        self.enterScope();

        if (kind == .forEachLoop) {
            if (self.index.childNode(id, 0)) |var_id| {
                const var_kind = self.tree.kindAt(var_id);
                if (var_kind == .identifier or var_kind == .typeIdentifier) {
                    const symbol = self.tree.dataAt(var_id);
                    const parameter = try self.emitLeaf(allocator, .parameter, .{}, symbol, var_id);
                    try self.bind(allocator, symbol, parameter.id, true);
                }
            }
        }

        switch (kind) {
            .whileLoop => if (self.index.child(id, 0)) |cond| {
                _ = try self.lowerMaybeExpr(allocator, cond, id);
            },
            .forLoop => if (self.index.child(id, 1)) |cond| {
                _ = try self.lowerMaybeExpr(allocator, cond, id);
            },
            .loop => if (self.index.child(id, 0)) |cond| {
                _ = try self.lowerMaybeExpr(allocator, cond, id);
            },
            else => {},
        }

        try self.lowerBlock(allocator, body);

        switch (kind) {
            .doWhileLoop => if (self.index.child(id, 1)) |cond| {
                _ = try self.lowerMaybeExpr(allocator, cond, id);
            },
            .forLoop => if (self.index.child(id, 2)) |post| {
                _ = try self.lowerMaybeExpr(allocator, post, id);
            },
            else => {},
        }

        const latch = try allocator.alloc(Id, phis.items.len);
        defer allocator.free(latch);
        for (phis.items, 0..) |phi, index| {
            latch[index] = self.env[phi.symbol];
        }

        self.restore(body_mark);
        self.scope_depth = outer_depth;

        for (phis.items, 0..) |phi, index| {
            const latch_value = if (latch[index] == phi.value.id) phi.initial else latch[index];
            self.dfg.explicit_operands.items[phi.latch_index] = latch_value;
        }
    }

    fn lowerSwitch(self: *Builder, allocator: std.mem.Allocator, id: ast.Id) Error!void {
        _ = try self.lowerChildExpr(allocator, id, 0);

        const body = self.index.childBlock(id, 1) orelse return;
        const outer_depth = self.scope_depth;

        var branches = std.ArrayList([]const Change).empty;
        defer {
            for (branches.items) |branch| allocator.free(branch);
            branches.deinit(allocator);
        }

        var has_default = false;

        for (self.index.blockValues(body)) |value| {
            if (isBlockValue(value)) continue;
            const case_id = asNodeValue(value);
            const case_kind = self.tree.kindAt(case_id);
            if (case_kind != .caseStatement and case_kind != .defaultCase) continue;
            if (case_kind == .defaultCase) has_default = true;

            if (case_kind == .caseStatement) {
                if (self.index.child(case_id, 0)) |case_value| {
                    _ = try self.lowerMaybeExpr(allocator, case_value, case_id);
                }
            }

            const body_slot: usize = if (case_kind == .caseStatement) 1 else 0;
            const case_body = self.index.childBlock(case_id, body_slot) orelse {
                const empty = try allocator.alloc(Change, 0);
                errdefer allocator.free(empty);
                try branches.append(allocator, empty);
                continue;
            };

            const mark = self.journal.items.len;
            self.enterScope();
            try self.lowerBlock(allocator, case_body);
            const changes = try self.collectChanges(allocator, mark, outer_depth);
            errdefer allocator.free(changes);
            self.restore(mark);
            self.scope_depth = outer_depth;
            try branches.append(allocator, changes);
        }

        if (!has_default) {
            const empty = try allocator.alloc(Change, 0);
            errdefer allocator.free(empty);
            try branches.append(allocator, empty);
        }

        try self.mergeManyBranches(allocator, branches.items, id);
    }

    fn lowerTry(self: *Builder, allocator: std.mem.Allocator, id: ast.Id) Error!void {
        const try_body = self.index.childBlock(id, 0) orelse return;
        const outer_depth = self.scope_depth;

        var branches = std.ArrayList([]const Change).empty;
        defer {
            for (branches.items) |branch| allocator.free(branch);
            branches.deinit(allocator);
        }

        const try_mark = self.journal.items.len;
        self.enterScope();
        try self.lowerBlock(allocator, try_body);
        const try_changes = try self.collectChanges(allocator, try_mark, outer_depth);
        errdefer allocator.free(try_changes);
        self.restore(try_mark);
        self.scope_depth = outer_depth;
        try branches.append(allocator, try_changes);

        if (self.index.childBlock(id, 1)) |catch_list| {
            for (self.index.blockValues(catch_list)) |value| {
                if (isBlockValue(value)) continue;
                const catch_id = asNodeValue(value);
                if (self.tree.kindAt(catch_id) != .catchClause) continue;
                const catch_body = self.index.childBlock(catch_id, 1) orelse continue;

                const mark = self.journal.items.len;
                self.enterScope();

                if (self.index.childNode(catch_id, 0)) |name_id| {
                    const name_kind = self.tree.kindAt(name_id);
                    if (name_kind == .identifier or name_kind == .typeIdentifier) {
                        const symbol = self.tree.dataAt(name_id);
                        const parameter = try self.emitLeaf(allocator, .parameter, .{}, symbol, name_id);
                        try self.bind(allocator, symbol, parameter.id, true);
                    }
                }

                try self.lowerBlock(allocator, catch_body);
                const changes = try self.collectChanges(allocator, mark, outer_depth);
                errdefer allocator.free(changes);
                self.restore(mark);
                self.scope_depth = outer_depth;
                try branches.append(allocator, changes);
            }
        }

        try self.mergeManyBranches(allocator, branches.items, id);

        if (self.index.childBlock(id, 2)) |finally_body| {
            if (self.index.blockValues(finally_body).len > 0) try self.lowerBlock(allocator, finally_body);
        }
    }

    fn mergeManyBranches(
        self: *Builder,
        allocator: std.mem.Allocator,
        branches: []const []const Change,
        origin: ast.Id,
    ) Error!void {
        if (branches.len == 0) return;

        var symbols = std.ArrayList(u32).empty;
        defer symbols.deinit(allocator);

        for (branches) |branch| {
            for (branch) |change| {
                if (change.symbol >= self.env.len) continue;
                try self.addUniqueSymbol(allocator, &symbols, change.symbol);
            }
        }

        for (symbols.items) |symbol| {
            const pre = self.env[symbol];
            const values = try allocator.alloc(Id, branches.len);
            defer allocator.free(values);

            var all_equal = true;
            var has_missing = false;

            for (branches, 0..) |branch, index| {
                const value = lookupChange(branch, symbol) orelse pre;
                values[index] = value;
                if (value != values[0]) all_equal = false;
                if (value == none) has_missing = true;
            }

            if (all_equal) {
                if (values.len > 0 and values[0] != pre) {
                    try self.bind(allocator, symbol, values[0], false);
                }
                continue;
            }
            if (has_missing) continue;

            const phi = try self.emitPhi(allocator, symbol, origin, values);
            try self.bind(allocator, symbol, phi.id, false);
        }
    }

    fn collectLoopAssigned(
        self: *Builder,
        allocator: std.mem.Allocator,
        id: ast.Id,
        kind: ast.Kind,
        symbols: *std.ArrayList(u32),
    ) Error!void {
        const body_slot: usize = switch (kind) {
            .whileLoop => 1,
            .doWhileLoop => 0,
            .forLoop => 3,
            .forEachLoop => 2,
            .loop => 1,
            else => return,
        };

        switch (kind) {
            .whileLoop, .loop => if (self.index.child(id, 0)) |cond| {
                try self.addAssignedValue(allocator, cond, symbols);
            },
            .doWhileLoop => if (self.index.child(id, 1)) |cond| {
                try self.addAssignedValue(allocator, cond, symbols);
            },
            .forLoop => {
                if (self.index.child(id, 1)) |cond| try self.addAssignedValue(allocator, cond, symbols);
                if (self.index.child(id, 2)) |post| try self.addAssignedValue(allocator, post, symbols);
            },
            .forEachLoop => {},
            else => {},
        }

        if (self.index.childBlock(id, body_slot)) |body| {
            try self.addAssignedBlock(allocator, body, symbols);
        }
    }

    fn addAssignedBlock(self: *Builder, allocator: std.mem.Allocator, block_id: u32, symbols: *std.ArrayList(u32)) Error!void {
        for (self.index.blockValues(block_id)) |value| {
            try self.addAssignedValue(allocator, value, symbols);
        }
    }

    fn addAssignedValue(self: *Builder, allocator: std.mem.Allocator, value: u32, symbols: *std.ArrayList(u32)) Error!void {
        if (isBlockValue(value)) {
            try self.addAssignedBlock(allocator, asBlockValue(value), symbols);
            return;
        }
        try self.addAssignedNode(allocator, asNodeValue(value), symbols);
    }

    fn addAssignedNode(self: *Builder, allocator: std.mem.Allocator, id: ast.Id, symbols: *std.ArrayList(u32)) Error!void {
        const kind = self.tree.kindAt(id);

        switch (kind) {
            .function,
            .lambda,
            .classDeclaration,
            .structDeclaration,
            .enumDeclaration,
            .interfaceDeclaration,
            .traitDeclaration,
            .importDeclaration,
            .typeAlias,
            => return,

            .variableDeclaration => {
                if (self.index.child(id, 0)) |name| try self.addAssignedNames(allocator, name, symbols);
                if (self.index.child(id, 2)) |value| try self.addAssignedValue(allocator, value, symbols);
            },
            .assignment => {
                if (self.index.child(id, 0)) |target| {
                    try self.addAssignedNames(allocator, target, symbols);
                    try self.addAssignedValue(allocator, target, symbols);
                }
                if (self.index.child(id, 1)) |value| try self.addAssignedValue(allocator, value, symbols);
            },
            else => {
                const shape = ast.shape(kind);
                var slot: usize = 0;
                while (slot < shape.arity) : (slot += 1) {
                    if (self.index.child(id, slot)) |child| {
                        try self.addAssignedValue(allocator, child, symbols);
                    }
                }
            },
        }
    }

    fn addAssignedNames(
        self: *Builder,
        allocator: std.mem.Allocator,
        value: u32,
        symbols: *std.ArrayList(u32),
    ) Error!void {
        if (isBlockValue(value)) {
            for (self.index.blockValues(asBlockValue(value))) |member| {
                try self.addAssignedNames(allocator, member, symbols);
            }
            return;
        }

        const id = asNodeValue(value);
        const kind = self.tree.kindAt(id);
        if (kind == .identifier or kind == .typeIdentifier) {
            try self.addUniqueSymbol(allocator, symbols, self.tree.dataAt(id));
        }
    }

    fn addUniqueSymbol(_: *Builder, allocator: std.mem.Allocator, symbols: *std.ArrayList(u32), symbol: u32) Error!void {
        for (symbols.items) |existing| {
            if (existing == symbol) return;
        }
        try symbols.append(allocator, symbol);
    }

    fn emit(self: *Builder, allocator: std.mem.Allocator, op: dfg_node.Op, flags: dfg_node.Flags, data: u32, origin: u32, refs: []const Ref) Error!Ref {
        self.operands.clearRetainingCapacity();
        try self.operands.ensureUnusedCapacity(allocator, refs.len);

        var remaining = refs.len;
        while (remaining > 0) {
            remaining -= 1;
            const ref = refs[remaining];
            var implicit = false;

            if (ref.fresh and self.stack.items.len > 0) {
                if (self.stack.items[self.stack.items.len - 1] == ref.id) {
                    _ = self.stack.pop();
                    implicit = true;
                }
            }

            self.operands.appendAssumeCapacity(.{
                .value = ref.id,
                .implicit = implicit,
            });
        }

        const id = try self.dfg.appendValue(allocator, op, flags, data, origin, self.operands.items);
        try self.stack.append(allocator, id);
        return .{ .id = id, .fresh = true };
    }

    fn emitLeaf(self: *Builder, allocator: std.mem.Allocator, op: dfg_node.Op, flags: dfg_node.Flags, data: u32, origin: u32) Error!Ref {
        return self.emit(allocator, op, flags, data, origin, &.{});
    }
};

fn lookupChange(changes: []const Change, symbol: u32) ?Id {
    for (changes) |change| {
        if (change.symbol == symbol) return change.value;
    }
    return null;
}

/// Build a data-flow graph for every function in the CFG.
pub fn build(
    allocator: std.mem.Allocator,
    tree: *const bonsai.Bonsai,
    cfg: *const cfg_mod.Cfg,
) !Dfg {
    var builder = try Builder.init(allocator, tree, cfg);
    errdefer builder.deinit(allocator);

    try builder.run(allocator);
    try builder.dfg.validate();

    const result = builder.dfg;
    builder.deinitScratch(allocator);
    return result;
}

test "straight line function tracks defs and reads" {
    const cfg_build = @import("../cfg/build.zig");

    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "f");

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .parameter, .{}, none_data);

    _ = try tree.appendNone(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNumberLiteral(std.testing.allocator, "1");
    _ = try tree.appendNumberLiteral(std.testing.allocator, "2");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(ast.Operator.add));
    _ = try tree.appendNode(std.testing.allocator, .variableDeclaration, .{}, none_data);

    _ = try tree.appendIdentifier(std.testing.allocator, "b");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendNumberLiteral(std.testing.allocator, "3");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(ast.Operator.mul));
    _ = try tree.appendNode(std.testing.allocator, .variableDeclaration, .{}, none_data);

    _ = try tree.appendIdentifier(std.testing.allocator, "b");
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, none_data);

    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .function, .{}, none_data, &.{ 1, 3 });
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, none_data, &.{1});

    try tree.validate();

    var cfg = try cfg_build.build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);
    try cfg.validate();

    var dfg = try build(std.testing.allocator, &tree, &cfg);
    defer dfg.deinit(std.testing.allocator);
    try dfg.validate();

    try std.testing.expectEqual(@as(usize, 2), dfg.functionCount());

    const function = dfg.functions.items[1];
    try std.testing.expectEqual(@as(Id, 0), function.value_start);
    try std.testing.expectEqual(@as(Id, 9), function.value_end);

    const start = function.value_start;
    try std.testing.expectEqual(dfg_node.Op.parameter, dfg.opAt(start + 0));
    try std.testing.expectEqual(dfg_node.Op.constant, dfg.opAt(start + 1));
    try std.testing.expectEqual(dfg_node.Op.constant, dfg.opAt(start + 2));
    try std.testing.expectEqual(dfg_node.Op.binary, dfg.opAt(start + 3));
    try std.testing.expectEqual(dfg_node.Op.store, dfg.opAt(start + 4));
    try std.testing.expectEqual(dfg_node.Op.constant, dfg.opAt(start + 5));
    try std.testing.expectEqual(dfg_node.Op.binary, dfg.opAt(start + 6));
    try std.testing.expectEqual(dfg_node.Op.store, dfg.opAt(start + 7));
    try std.testing.expectEqual(dfg_node.Op.return_, dfg.opAt(start + 8));

    try std.testing.expectEqualStrings("a", tree.identifierValue(dfg.dataAt(start + 4)));
    try std.testing.expectEqualStrings("b", tree.identifierValue(dfg.dataAt(start + 7)));
    try std.testing.expectEqualStrings("x", tree.identifierValue(dfg.dataAt(start + 0)));

    var decoded = try dfg.decodeFunction(std.testing.allocator, 1);
    defer decoded.deinit(std.testing.allocator);

    try std.testing.expectEqualSlices(
        Id,
        &.{ start + 5, start + 4 },
        decoded.values[6].operands,
    );
    try std.testing.expectEqualSlices(
        Id,
        &.{start + 7},
        decoded.values[8].operands,
    );
}

test "if else creates a phi for the assigned symbol" {
    const cfg_build = @import("../cfg/build.zig");

    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "f");

    _ = try tree.appendIdentifier(std.testing.allocator, "c");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .parameter, .{}, none_data);

    _ = try tree.appendNone(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNumberLiteral(std.testing.allocator, "1");
    _ = try tree.appendNode(std.testing.allocator, .variableDeclaration, .{}, none_data);

    _ = try tree.appendIdentifier(std.testing.allocator, "c");

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNumberLiteral(std.testing.allocator, "2");
    _ = try tree.appendNode(std.testing.allocator, .assignment, .{}, @backingInt(ast.Operator.assign));
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .ifStatement, .{}, none_data, &.{1});

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNumberLiteral(std.testing.allocator, "3");
    _ = try tree.appendNode(std.testing.allocator, .assignment, .{}, @backingInt(ast.Operator.assign));
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .elseStatement, .{}, none_data, &.{1});

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, none_data);

    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .function, .{}, none_data, &.{ 1, 4 });
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, none_data, &.{1});

    try tree.validate();

    var cfg = try cfg_build.build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var dfg = try build(std.testing.allocator, &tree, &cfg);
    defer dfg.deinit(std.testing.allocator);
    try dfg.validate();

    const function = dfg.functions.items[1];
    try std.testing.expectEqual(@as(Id, 9), function.value_end - function.value_start);
    try std.testing.expectEqual(dfg_node.Op.phi, dfg.opAt(function.value_start + 7));

    var decoded = try dfg.decodeFunction(std.testing.allocator, 1);
    defer decoded.deinit(std.testing.allocator);

    try std.testing.expectEqualSlices(
        Id,
        &.{ function.value_start + 4, function.value_start + 6 },
        decoded.values[7].operands,
    );
    try std.testing.expectEqualSlices(
        Id,
        &.{function.value_start + 7},
        decoded.values[8].operands,
    );
}

test "while loop patches the phi latch value" {
    const cfg_build = @import("../cfg/build.zig");

    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "f");

    _ = try tree.appendIdentifier(std.testing.allocator, "n");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .parameter, .{}, none_data);

    _ = try tree.appendNone(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNumberLiteral(std.testing.allocator, "0");
    _ = try tree.appendNode(std.testing.allocator, .variableDeclaration, .{}, none_data);

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendIdentifier(std.testing.allocator, "n");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(ast.Operator.lt));

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNumberLiteral(std.testing.allocator, "1");
    _ = try tree.appendNode(std.testing.allocator, .binaryExpression, .{}, @backingInt(ast.Operator.add));
    _ = try tree.appendNode(std.testing.allocator, .assignment, .{}, @backingInt(ast.Operator.assign));
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .whileLoop, .{}, none_data, &.{1});

    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, none_data);

    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .function, .{}, none_data, &.{ 1, 3 });
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, none_data, &.{1});

    try tree.validate();

    var cfg = try cfg_build.build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var dfg = try build(std.testing.allocator, &tree, &cfg);
    defer dfg.deinit(std.testing.allocator);
    try dfg.validate();

    const function = dfg.functions.items[1];
    try std.testing.expectEqual(@as(Id, 9), function.value_end - function.value_start);
    try std.testing.expectEqual(dfg_node.Op.phi, dfg.opAt(function.value_start + 3));

    var decoded = try dfg.decodeFunction(std.testing.allocator, 1);
    defer decoded.deinit(std.testing.allocator);

    const start = function.value_start;
    try std.testing.expectEqualSlices(
        Id,
        &.{ start + 2, start + 7 },
        decoded.values[3].operands,
    );
    try std.testing.expectEqualSlices(
        Id,
        &.{start + 3},
        decoded.values[8].operands,
    );
}
