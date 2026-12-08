const std = @import("std");
const ast = @import("node.zig");
const bonsai = @import("bonsai.zig");
const cfg_node = @import("cfg_node.zig");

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
    arena: std.heap.ArenaAllocator,
    tree: *const bonsai.Bonsai,
    root: AstValue,

    pub fn init(allocator: std.mem.Allocator, tree: *const bonsai.Bonsai) !View {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const root = try decodeValue(tree, arena.allocator(), allocator);
        return .{
            .arena = arena,
            .tree = tree,
            .root = root,
        };
    }

    pub fn deinit(self: *View) void {
        self.arena.deinit();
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

pub fn decodeValue(
    tree: *const bonsai.Bonsai,
    arena: std.mem.Allocator,
    scratch: std.mem.Allocator,
) !AstValue {
    var stack = std.ArrayList(AstValue).empty;
    defer stack.deinit(scratch);

    var block_cursor: usize = 0;
    var node_index: usize = 0;
    while (node_index < tree.nodes.len) : (node_index += 1) {
        const kind = tree.kindAt(@intCast(node_index));
        const shape = ast.shape(kind);

        var slots: [ast.max_arity]AstValue = undefined;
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
                const values = try arena.alloc(AstValue, size);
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
        }
        block_cursor = next_block;

        const children = try arena.alloc(AstValue, shape.arity);
        @memcpy(children, slots[0..shape.arity]);
        try stack.append(scratch, .{ .node = .{
            .id = @intCast(node_index),
            .children = children,
        } });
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
    defer view.deinit();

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
