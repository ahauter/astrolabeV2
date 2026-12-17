const std = @import("std");
const node = @import("../ast/node.zig");
const bonsai = @import("../ast/bonsai.zig");
const cfg_node = @import("node.zig");

pub const Id = cfg_node.Id;
pub const BlockRef = cfg_node.BlockRef;
pub const EdgeKind = cfg_node.EdgeKind;
pub const Block = cfg_node.Block;
pub const FunctionRange = cfg_node.FunctionRange;
pub const Target = cfg_node.Target;
pub const none_id = cfg_node.none_id;
pub const none_block = cfg_node.none_block;

pub const Cfg = struct {
    bonsai: *const bonsai.Bonsai,

    blocks: std.MultiArrayList(Block) = .empty,
    successors: std.ArrayList(Id) = .empty,
    edge_kinds: std.ArrayList(EdgeKind) = .empty,
    targets: std.ArrayList(Target) = .empty,
    functions: std.ArrayList(FunctionRange) = .empty,

    entry: Id = none_id,
    exit: Id = none_id,

    pub const ValidateError = error{
        EmptyCfg,
        InvalidBlock,
        InvalidEdge,
        InvalidTarget,
        InvalidFunction,
    };

    pub fn init(tree: *const bonsai.Bonsai) Cfg {
        return .{
            .bonsai = tree,
        };
    }

    pub fn deinit(self: *Cfg, allocator: std.mem.Allocator) void {
        self.blocks.deinit(allocator);
        self.successors.deinit(allocator);
        self.edge_kinds.deinit(allocator);
        self.targets.deinit(allocator);
        self.functions.deinit(allocator);
        self.* = undefined;
    }

    pub fn blockCount(self: *const Cfg) usize {
        return self.blocks.len;
    }

    pub fn edgeCount(self: *const Cfg) usize {
        return self.successors.items.len;
    }

    pub fn targetCount(self: *const Cfg) usize {
        return self.targets.items.len;
    }

    pub fn blockRef(self: *const Cfg, id: Id) BlockRef {
        return self.blocks.items(.ref)[id];
    }

    pub fn blockValue(self: *const Cfg, id: Id) u32 {
        const ref = self.blockRef(id);
        if (ref.block == none_block) return 0;
        return self.bonsai.blockSizes()[ref.block];
    }

    pub fn edgeStart(self: *const Cfg, id: Id) u32 {
        return self.blocks.items(.edge_start)[id];
    }

    pub fn edgeEnd(self: *const Cfg, id: Id) u32 {
        if (id + 1 >= self.blocks.len) return @intCast(self.successors.items.len);
        return self.blocks.items(.edge_start)[id + 1];
    }

    pub fn successorsOf(self: *const Cfg, id: Id) []const Id {
        return self.successors.items[self.edgeStart(id)..self.edgeEnd(id)];
    }

    pub fn edgeKindsOf(self: *const Cfg, id: Id) []const EdgeKind {
        return self.edge_kinds.items[self.edgeStart(id)..self.edgeEnd(id)];
    }

    pub fn appendBlock(self: *Cfg, allocator: std.mem.Allocator, ref: BlockRef) !Id {
        try self.blocks.ensureUnusedCapacity(allocator, 1);
        const id = std.math.cast(Id, self.blocks.len) orelse return error.TooManyBlocks;
        self.blocks.appendAssumeCapacity(.{
            .ref = ref,
            .edge_start = 0,
        });
        return id;
    }

    pub fn appendTarget(self: *Cfg, allocator: std.mem.Allocator, block: Id, member: u32) !u32 {
        const id = std.math.cast(u32, self.targets.items.len) orelse return error.TooManyTargets;
        try self.targets.append(allocator, .{ .block = block, .member = member });
        return id;
    }

    pub fn validate(self: *const Cfg) ValidateError!void {
        if (self.blocks.len == 0) return error.EmptyCfg;

        if (self.entry != none_id and self.entry >= self.blocks.len) return error.InvalidBlock;
        if (self.exit != none_id and self.exit >= self.blocks.len) return error.InvalidBlock;

        var previous_start: u32 = 0;
        var block_id: Id = 0;
        while (block_id < self.blocks.len) : (block_id += 1) {
            const ref = self.blockRef(block_id);
            if (ref.node != node.none) {
                if (ref.node >= self.bonsai.nodeCount()) return error.InvalidBlock;
                if (ref.block >= self.bonsai.blockCount()) return error.InvalidBlock;
            }

            const start = self.edgeStart(block_id);
            if (start < previous_start) return error.InvalidEdge;
            if (start > self.successors.items.len) return error.InvalidEdge;
            previous_start = start;

            const end = self.edgeEnd(block_id);
            if (end < start or end > self.successors.items.len) return error.InvalidEdge;

            var edge = start;
            while (edge < end) : (edge += 1) {
                const kind = self.edge_kinds.items[edge];
                const target = self.successors.items[edge];

                switch (kind) {
                    .jump, .true_branch, .false_branch, .case_edge, .default_edge, .exception_edge => {
                        if (target >= self.blocks.len) return error.InvalidEdge;
                    },
                    .goto_edge => {
                        if (target >= self.targets.items.len) return error.InvalidTarget;
                    },
                    .next_member, .back_edge, .continue_edge, .break_edge, .return_edge, .resume_edge => {
                        if (target != none_id) return error.InvalidEdge;
                    },
                }
            }
        }

        if (previous_start > self.successors.items.len) return error.InvalidEdge;
        if (self.successors.items.len != self.edge_kinds.items.len) return error.InvalidEdge;

        for (self.targets.items) |target| {
            if (target.block >= self.blocks.len) return error.InvalidTarget;
            if (target.member > self.blockValue(target.block)) return error.InvalidTarget;
        }

        for (self.functions.items) |function| {
            if (function.entry >= self.blocks.len) return error.InvalidFunction;
            if (function.exit >= self.blocks.len) return error.InvalidFunction;
            if (function.block_start > function.block_end) return error.InvalidFunction;
            if (function.block_end > self.blocks.len) return error.InvalidFunction;
            if (function.name != node.none and function.name >= self.bonsai.nodeCount()) {
                return error.InvalidFunction;
            }
        }
    }
};

test "cfg block value and edge ranges" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    const block = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, node.none_data, &.{1});

    var cfg = Cfg.init(&tree);
    defer cfg.deinit(std.testing.allocator);

    const first = try cfg.appendBlock(std.testing.allocator, .{ .node = block, .block = 0 });
    const second = try cfg.appendBlock(std.testing.allocator, .{ .node = node.none, .block = none_block });

    try cfg.successors.append(std.testing.allocator, second);
    try cfg.edge_kinds.append(std.testing.allocator, .jump);
    cfg.blocks.items(.edge_start)[first] = 0;
    cfg.blocks.items(.edge_start)[second] = 1;
    cfg.entry = first;
    cfg.exit = second;

    try cfg.validate();
    try std.testing.expectEqual(@as(u32, 1), cfg.blockValue(first));
    try std.testing.expectEqual(@as(usize, 1), cfg.successorsOf(first).len);
    try std.testing.expectEqual(EdgeKind.jump, cfg.edgeKindsOf(first)[0]);
}
