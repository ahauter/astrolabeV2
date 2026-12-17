const std = @import("std");
const ast = @import("../ast/node.zig");
const bonsai = @import("../ast/bonsai.zig");
const cfg_node = @import("node.zig");

pub const AstValue = union(enum) {
    node: AstNode,
    block: AstBlock,
};

pub const AstNode = struct {
    id: ast.Id,
    children: []AstValue,
};

pub const AstBlock = struct {
    owner: ast.Id,
    block_id: u32,
    values: []AstValue,
};

pub const View = struct {
    tree: *const bonsai.Bonsai,
    root: AstValue,

    pub fn init(allocator: std.mem.Allocator, tree: *const bonsai.Bonsai) !View {
        const root = try decodeValue(allocator, tree);
        return .{
            .tree = tree,
            .root = root,
        };
    }

    pub fn deinit(self: *View, allocator: std.mem.Allocator) void {
        deinitValue(allocator, self.root);
        self.* = undefined;
    }

    pub fn findBlock(self: *const View, ref: cfg_node.BlockRef) ?AstBlock {
        return findBlockIn(self.root, ref);
    }

    pub fn blockValues(self: *const View, ref: cfg_node.BlockRef) ![]AstValue {
        const block = self.findBlock(ref) orelse return error.InvalidBlock;
        return block.values;
    }

    pub fn kindOf(self: *const View, value: AstValue) ?ast.Kind {
        return switch (value) {
            .node => |n| self.tree.kindAt(n.id),
            .block => null,
        };
    }
};

fn deinitValue(allocator: std.mem.Allocator, value: AstValue) void {
    switch (value) {
        .node => |n| {
            for (n.children) |child| deinitValue(allocator, child);
            allocator.free(n.children);
        },
        .block => |b| {
            for (b.values) |child| deinitValue(allocator, child);
            allocator.free(b.values);
        },
    }
}

pub fn decodeValue(allocator: std.mem.Allocator, tree: *const bonsai.Bonsai) !AstValue {
    var stack = std.ArrayList(AstValue).empty;
    defer stack.deinit(allocator);
    errdefer for (stack.items) |item| deinitValue(allocator, item);

    var block_cursor: usize = 0;
    var node_index: usize = 0;
    while (node_index < tree.nodes.len) : (node_index += 1) {
        const kind = tree.kindAt(@intCast(node_index));
        const shape = ast.shape(kind);

        var slots: [ast.max_arity]AstValue = undefined;
        var pending: [ast.max_arity]AstValue = undefined;
        var pending_count: usize = 0;
        errdefer for (pending[0..pending_count]) |value| deinitValue(allocator, value);
        var next_block = block_cursor;
        var slot: usize = shape.arity;
        while (slot > 0) {
            slot -= 1;
            if (ast.hasBlockSlot(kind, slot)) {
                const block_id: u32 = @intCast(next_block);
                next_block += 1;
                const size: usize = tree.blockSizes()[block_id];
                if (size > stack.items.len) return error.InvalidTree;
                const start = stack.items.len - size;
                const values = try allocator.alloc(AstValue, size);
                @memcpy(values, stack.items[start..]);
                stack.shrinkRetainingCapacity(start);
                slots[slot] = .{ .block = .{
                    .owner = @intCast(node_index),
                    .block_id = block_id,
                    .values = values,
                } };
            } else {
                slots[slot] = stack.pop().?;
            }
            pending[pending_count] = slots[slot];
            pending_count += 1;
        }
        block_cursor = next_block;

        const children = try allocator.alloc(AstValue, shape.arity);
        @memcpy(children, slots[0..shape.arity]);
        pending_count = 0;

        const ast_value: AstValue = .{ .node = .{
            .id = @intCast(node_index),
            .children = children,
        } };
        errdefer deinitValue(allocator, ast_value);
        try stack.append(allocator, ast_value);
    }

    if (stack.items.len != 1) return error.InvalidTree;
    return stack.items[0];
}

pub fn findBlockIn(value: AstValue, ref: cfg_node.BlockRef) ?AstBlock {
    return switch (value) {
        .node => |n| blk: {
            for (n.children) |child| {
                if (findBlockIn(child, ref)) |block| break :blk block;
            }
            break :blk null;
        },
        .block => |b| blk: {
            if (b.owner == ref.node and b.block_id == ref.block) break :blk b;
            for (b.values) |child| {
                if (findBlockIn(child, ref)) |block| break :blk block;
            }
            break :blk null;
        },
    };
}

pub fn blockMembers(
    allocator: std.mem.Allocator,
    tree: *const bonsai.Bonsai,
    ref: cfg_node.BlockRef,
) ![]ast.Id {
    var view = try View.init(allocator, tree);
    defer view.deinit(allocator);

    const block = view.findBlock(ref) orelse return error.InvalidBlock;
    const members = try allocator.alloc(ast.Id, block.values.len);
    for (block.values, 0..) |value, index| {
        members[index] = switch (value) {
            .node => |n| n.id,
            .block => return error.InvalidTree,
        };
    }
    return members;
}
