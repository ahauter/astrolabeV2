const std = @import("std");
const ast = @import("node.zig");
const bonsai = @import("bonsai.zig");
const cfg_node = @import("cfg_node.zig");
const cfg_mod = @import("cfg.zig");
const cfg_ast = @import("cfg_ast.zig");

const Id = cfg_mod.Id;
const EdgeKind = cfg_node.EdgeKind;
const AstValue = cfg_ast.AstValue;
const AstNode = cfg_ast.AstNode;
const AstBlock = cfg_ast.AstBlock;
const none_id = cfg_node.none_id;

pub const Loc = struct {
    block: Id,
    member: u32,
};

pub const Location = struct {
    block: Id,
    member: u32,
    node: ast.Id,
};

pub const Report = struct {
    locations: []Location,
    unreachable_blocks: []Id,

    pub fn deinit(self: *Report, allocator: std.mem.Allocator) void {
        allocator.free(self.locations);
        allocator.free(self.unreachable_blocks);
        self.* = undefined;
    }

    pub fn unreachableCount(self: *const Report) usize {
        return self.locations.len;
    }
};

const LexicalInfo = struct {
    function_exit: Id = none_id,
    resume_target: ?Loc = null,
    loop_header: ?Loc = null,
    break_target: ?Loc = null,
};

const Context = struct {
    function_exit: Id,
    resume_target: ?Loc,
    loop_header: ?Loc,
    break_target: ?Loc,
};

const Analysis = struct {
    cfg: *const cfg_mod.Cfg,
    view: *const cfg_ast.View,
    block_map: std.AutoHashMapUnmanaged(u64, Id) = .empty,
    lexical: []LexicalInfo = &.{},
    member_starts: []?[]u32 = &.{},
    offsets: []usize = &.{},
    visited: []bool = &.{},
    work: std.ArrayList(Loc) = .empty,

    fn init(
        allocator: std.mem.Allocator,
        cfg: *const cfg_mod.Cfg,
        view: *const cfg_ast.View,
    ) !Analysis {
        var self = Analysis{
            .cfg = cfg,
            .view = view,
        };
        errdefer self.deinit(allocator);

        const count = cfg.blockCount();
        self.lexical = try allocator.alloc(LexicalInfo, count);
        for (self.lexical) |*info| info.* = .{};
        self.member_starts = try allocator.alloc(?[]u32, count);
        for (self.member_starts) |*starts| starts.* = null;
        self.offsets = try allocator.alloc(usize, count + 1);

        var block_id: Id = 0;
        while (block_id < count) : (block_id += 1) {
            const ref = cfg.blockRef(block_id);
            if (ref.node == ast.none) continue;
            try self.block_map.put(allocator, blockKey(ref), block_id);
        }

        return self;
    }

    fn deinit(self: *Analysis, allocator: std.mem.Allocator) void {
        for (self.member_starts) |maybe_starts| {
            if (maybe_starts) |starts| allocator.free(starts);
        }
        allocator.free(self.member_starts);
        allocator.free(self.lexical);
        allocator.free(self.offsets);
        if (self.visited.len > 0) allocator.free(self.visited);
        self.work.deinit(allocator);
        self.block_map.deinit(allocator);
        self.* = undefined;
    }

    fn run(self: *Analysis, allocator: std.mem.Allocator) !void {
        try self.buildLexical(allocator);

        var total: usize = 0;
        var block_id: Id = 0;
        while (block_id < self.cfg.blockCount()) : (block_id += 1) {
            self.offsets[block_id] = total;
            total += @as(usize, self.cfg.blockValue(block_id)) + 1;
        }
        self.offsets[self.cfg.blockCount()] = total;

        self.visited = try allocator.alloc(bool, total);
        @memset(self.visited, false);

        for (self.cfg.functions.items) |function| {
            try self.push(allocator, .{ .block = function.entry, .member = 0 });
        }

        while (self.work.pop()) |loc| {
            try self.process(allocator, loc);
        }
    }

    fn buildLexical(self: *Analysis, allocator: std.mem.Allocator) anyerror!void {
        for (self.cfg.functions.items) |function| {
            const entry_edges = self.cfg.successorsOf(function.entry);
            if (entry_edges.len == 0) continue;
            const body_id = entry_edges[0];
            const ref = self.cfg.blockRef(body_id);
            const body = self.view.findBlock(ref) orelse return error.InvalidBlock;
            try self.visitBlock(allocator, body_id, body, .{
                .function_exit = function.exit,
                .resume_target = null,
                .loop_header = null,
                .break_target = null,
            });
        }
    }

    fn visitBlock(self: *Analysis, allocator: std.mem.Allocator, block_id: Id, block: AstBlock, context: Context) anyerror!void {
        self.lexical[block_id] = .{
            .function_exit = context.function_exit,
            .resume_target = context.resume_target,
            .loop_header = context.loop_header,
            .break_target = context.break_target,
        };

        var member: usize = 0;
        while (member < block.values.len) : (member += 1) {
            const n = switch (block.values[member]) {
                .node => |node_value| node_value,
                .block => continue,
            };
            const kind = self.view.tree.kindAt(n.id);

            switch (kind) {
                .function, .lambda => {},
                .ifStatement => try self.visitIf(allocator, block_id, block, n, member, context),
                .elseStatement => {
                    if (childBlock(n, 0)) |else_body| {
                        if (self.blockIdFor(else_body)) |else_id| {
                            try self.visitBlock(allocator, else_id, else_body, .{
                                .function_exit = context.function_exit,
                                .resume_target = .{ .block = block_id, .member = @intCast(member + 1) },
                                .loop_header = context.loop_header,
                                .break_target = context.break_target,
                            });
                        }
                    }
                },
                .whileLoop, .doWhileLoop, .forLoop, .forEachLoop, .loop => {
                    try self.visitLoop(allocator, block_id, n, kind, member, context);
                },
                .switchStatement => try self.visitSwitch(allocator, block_id, n, member, context),
                .tryStatement => try self.visitTry(allocator, block_id, n, member, context),
                .blockStatement, .blockExpression => {
                    if (childBlock(n, 0)) |child_body| {
                        if (self.blockIdFor(child_body)) |child_id| {
                            try self.visitBlock(allocator, child_id, child_body, .{
                                .function_exit = context.function_exit,
                                .resume_target = .{ .block = block_id, .member = @intCast(member + 1) },
                                .loop_header = context.loop_header,
                                .break_target = context.break_target,
                            });
                        }
                    }
                },
                .labeledStatement => {
                    if (childBlock(n, 1)) |label_body| {
                        if (self.blockIdFor(label_body)) |label_id| {
                            try self.visitBlock(allocator, label_id, label_body, .{
                                .function_exit = context.function_exit,
                                .resume_target = .{ .block = block_id, .member = @intCast(member + 1) },
                                .loop_header = context.loop_header,
                                .break_target = context.break_target,
                            });
                        }
                    }
                },
                else => {},
            }
        }
    }

    fn visitIf(
        self: *Analysis,
        allocator: std.mem.Allocator,
        block_id: Id,
        block: AstBlock,
        n: AstNode,
        member: usize,
        context: Context,
    ) anyerror!void {
        const then_body = childBlock(n, 1) orelse return;

        var continuation: u32 = @intCast(member + 1);
        var else_body: ?AstBlock = null;
        if (member + 1 < block.values.len) {
            const next = block.values[member + 1];
            if (next == .node and self.view.tree.kindAt(next.node.id) == .elseStatement) {
                continuation = @intCast(member + 2);
                else_body = childBlock(next.node, 0);
            }
        }

        if (self.blockIdFor(then_body)) |then_id| {
            try self.visitBlock(allocator, then_id, then_body, .{
                .function_exit = context.function_exit,
                .resume_target = .{ .block = block_id, .member = continuation },
                .loop_header = context.loop_header,
                .break_target = context.break_target,
            });
        }

        if (else_body) |body| {
            if (self.blockIdFor(body)) |else_id| {
                try self.visitBlock(allocator, else_id, body, .{
                    .function_exit = context.function_exit,
                    .resume_target = .{ .block = block_id, .member = continuation },
                    .loop_header = context.loop_header,
                    .break_target = context.break_target,
                });
            }
        }
    }

    fn visitLoop(
        self: *Analysis,
        allocator: std.mem.Allocator,
        block_id: Id,
        n: AstNode,
        kind: ast.Kind,
        member: usize,
        context: Context,
    ) anyerror!void {
        const body_slot: usize = switch (kind) {
            .whileLoop => 1,
            .doWhileLoop => 0,
            .forLoop => 3,
            .forEachLoop => 2,
            .loop => 1,
            else => unreachable,
        };
        const body = childBlock(n, body_slot) orelse return;
        const body_id = self.blockIdFor(body) orelse return;

        const header = Loc{ .block = block_id, .member = @intCast(member) };
        const break_target = Loc{ .block = block_id, .member = @intCast(member + 1) };

        try self.visitBlock(allocator, body_id, body, .{
            .function_exit = context.function_exit,
            .resume_target = break_target,
            .loop_header = header,
            .break_target = break_target,
        });
    }

    fn visitSwitch(
        self: *Analysis,
        allocator: std.mem.Allocator,
        block_id: Id,
        n: AstNode,
        member: usize,
        context: Context,
    ) anyerror!void {
        const body = childBlock(n, 1) orelse return;
        const break_target = Loc{ .block = block_id, .member = @intCast(member + 1) };

        for (body.values) |value| {
            const case_node = switch (value) {
                .node => |node_value| node_value,
                .block => continue,
            };
            const kind = self.view.tree.kindAt(case_node.id);
            const body_slot: usize = switch (kind) {
                .caseStatement => 1,
                .defaultCase => 0,
                else => continue,
            };
            const case_body = childBlock(case_node, body_slot) orelse continue;
            const case_id = self.blockIdFor(case_body) orelse continue;
            try self.visitBlock(allocator, case_id, case_body, .{
                .function_exit = context.function_exit,
                .resume_target = break_target,
                .loop_header = context.loop_header,
                .break_target = break_target,
            });
        }
    }

    fn visitTry(
        self: *Analysis,
        allocator: std.mem.Allocator,
        block_id: Id,
        n: AstNode,
        member: usize,
        context: Context,
    ) anyerror!void {
        const after = Loc{ .block = block_id, .member = @intCast(member + 1) };

        if (childBlock(n, 0)) |try_body| {
            if (self.blockIdFor(try_body)) |try_id| {
                try self.visitBlock(allocator, try_id, try_body, .{
                    .function_exit = context.function_exit,
                    .resume_target = after,
                    .loop_header = context.loop_header,
                    .break_target = context.break_target,
                });
            }
        }

        if (childBlock(n, 1)) |catch_list| {
            for (catch_list.values) |value| {
                const catch_node = switch (value) {
                    .node => |node_value| node_value,
                    .block => continue,
                };
                if (self.view.tree.kindAt(catch_node.id) != .catchClause) continue;
                const catch_body = childBlock(catch_node, 1) orelse continue;
                const catch_id = self.blockIdFor(catch_body) orelse continue;
                try self.visitBlock(allocator, catch_id, catch_body, .{
                    .function_exit = context.function_exit,
                    .resume_target = after,
                    .loop_header = context.loop_header,
                    .break_target = context.break_target,
                });
            }
        }

        if (childBlock(n, 2)) |finally_body| {
            if (finally_body.values.len == 0) return;
            const finally_id = self.blockIdFor(finally_body) orelse return;
            try self.visitBlock(allocator, finally_id, finally_body, .{
                .function_exit = context.function_exit,
                .resume_target = after,
                .loop_header = context.loop_header,
                .break_target = context.break_target,
            });
        }
    }

    fn memberEdgeCount(self: *Analysis, block: AstBlock, member: usize) !u32 {
        const n = switch (block.values[member]) {
            .node => |node_value| node_value,
            .block => return 0,
        };
        const kind = self.view.tree.kindAt(n.id);
        return switch (kind) {
            .ifStatement => if (childBlock(n, 1) != null) 2 else 0,
            .elseStatement => if (self.isCompanionElse(block, member))
                0
            else if (childBlock(n, 0) != null)
                1
            else
                0,
            .whileLoop, .doWhileLoop, .forLoop, .forEachLoop, .loop => blk: {
                const body_slot: usize = switch (kind) {
                    .whileLoop => 1,
                    .doWhileLoop => 0,
                    .forLoop => 3,
                    .forEachLoop => 2,
                    .loop => 1,
                    else => unreachable,
                };
                break :blk (if (childBlock(n, body_slot) != null) @as(u32, 1) else 0) + 1;
            },
            .switchStatement => self.switchEdgeCount(n),
            .tryStatement => self.tryEdgeCount(n),
            .returnStatement, .yieldStatement, .throwStatement => 1,
            .breakStatement, .continueStatement => 1,
            .gotoStatement => if (childNode(n, 0) != null and self.isIdentifier(childNode(n, 0).?.id)) 1 else 0,
            .blockStatement, .blockExpression => if (childBlock(n, 0) != null) 1 else 0,
            .labeledStatement => if (childBlock(n, 1) != null) 1 else 0,
            else => 0,
        };
    }

    fn switchEdgeCount(self: *Analysis, n: AstNode) u32 {
        const body = childBlock(n, 1) orelse return 0;
        var count: u32 = 0;
        var has_default = false;
        for (body.values) |value| {
            const case_node = switch (value) {
                .node => |node_value| node_value,
                .block => continue,
            };
            const kind = self.view.tree.kindAt(case_node.id);
            switch (kind) {
                .caseStatement => {
                    if (childBlock(case_node, 1) != null) count += 1;
                },
                .defaultCase => {
                    has_default = true;
                    if (childBlock(case_node, 0) != null) count += 1;
                },
                else => {},
            }
        }
        if (count == 0) return 1;
        if (!has_default) count += 1;
        return count;
    }

    fn tryEdgeCount(self: *Analysis, n: AstNode) u32 {
        if (childBlock(n, 0) == null) return 0;
        var catches: u32 = 0;
        if (childBlock(n, 1)) |catch_list| {
            for (catch_list.values) |value| {
                const catch_node = switch (value) {
                    .node => |node_value| node_value,
                    .block => continue,
                };
                if (self.view.tree.kindAt(catch_node.id) != .catchClause) continue;
                if (childBlock(catch_node, 1) != null) catches += 1;
            }
        }
        const has_finally = if (childBlock(n, 2)) |finally_body| finally_body.values.len > 0 else false;
        return 1 + if (catches == 0) @as(u32, if (has_finally) 1 else 0) else catches;
    }

    fn isCompanionElse(self: *Analysis, block: AstBlock, member: usize) bool {
        if (member == 0) return false;
        const current = switch (block.values[member]) {
            .node => |n| n,
            .block => return false,
        };
        if (self.view.tree.kindAt(current.id) != .elseStatement) return false;
        const previous = switch (block.values[member - 1]) {
            .node => |n| n,
            .block => return false,
        };
        return self.view.tree.kindAt(previous.id) == .ifStatement;
    }

    fn ensureMemberStarts(self: *Analysis, allocator: std.mem.Allocator, block_id: Id) ![]u32 {
        if (self.member_starts[block_id]) |starts| return starts;

        const ref = self.cfg.blockRef(block_id);
        if (ref.node == ast.none) {
            const starts = try allocator.alloc(u32, 1);
            starts[0] = self.cfg.edgeStart(block_id);
            self.member_starts[block_id] = starts;
            return starts;
        }
        const block = self.view.findBlock(ref) orelse return error.InvalidBlock;
        const starts = try allocator.alloc(u32, block.values.len + 1);
        errdefer allocator.free(starts);

        var cursor = self.cfg.edgeStart(block_id);
        for (block.values, 0..) |_, member| {
            starts[member] = cursor;
            cursor += try self.memberEdgeCount(block, member);
        }
        starts[block.values.len] = cursor;
        if (cursor > self.cfg.edgeEnd(block_id)) return error.InvalidLayout;

        self.member_starts[block_id] = starts;
        return starts;
    }

    fn process(self: *Analysis, allocator: std.mem.Allocator, loc: Loc) !void {
        const starts = try self.ensureMemberStarts(allocator, loc.block);
        const member_count = self.cfg.blockValue(loc.block);

        if (loc.member == member_count) {
            var edge = starts[member_count];
            const end = self.cfg.edgeEnd(loc.block);
            while (edge < end) : (edge += 1) {
                try self.enqueueResolved(allocator, loc.block, loc.member, edge);
            }
            return;
        }

        const begin = starts[loc.member];
        const end = starts[loc.member + 1];
        if (begin == end) {
            try self.push(allocator, .{ .block = loc.block, .member = loc.member + 1 });
            return;
        }

        var edge = begin;
        while (edge < end) : (edge += 1) {
            try self.enqueueResolved(allocator, loc.block, loc.member, edge);
        }
    }

    fn enqueueResolved(self: *Analysis, allocator: std.mem.Allocator, block_id: Id, member: u32, edge: u32) !void {
        const target = self.cfg.successors.items[edge];
        const kind = self.cfg.edge_kinds.items[edge];
        const destination = try self.resolve(block_id, member, target, kind);
        if (destination) |loc| try self.push(allocator, loc);
    }

    fn resolve(
        self: *Analysis,
        block_id: Id,
        member: u32,
        target: Id,
        kind: EdgeKind,
    ) !?Loc {
        return switch (kind) {
            .jump, .true_branch, .false_branch, .case_edge, .default_edge, .exception_edge => blk: {
                if (target >= self.cfg.blockCount()) return error.InvalidEdge;
                break :blk .{ .block = target, .member = 0 };
            },
            .next_member => .{ .block = block_id, .member = member + 1 },
            .resume_edge => self.lexical[block_id].resume_target orelse error.InvalidContext,
            .back_edge, .continue_edge => self.lexical[block_id].loop_header orelse error.InvalidContext,
            .break_edge => self.lexical[block_id].break_target orelse error.InvalidContext,
            .return_edge => blk: {
                const exit = self.lexical[block_id].function_exit;
                if (exit == none_id) return error.InvalidContext;
                break :blk .{ .block = exit, .member = 0 };
            },
            .goto_edge => blk: {
                if (target >= self.cfg.targets.items.len) return error.InvalidTarget;
                const goto_target = self.cfg.targets.items[target];
                break :blk .{ .block = goto_target.block, .member = goto_target.member };
            },
        };
    }

    fn push(self: *Analysis, allocator: std.mem.Allocator, loc: Loc) !void {
        if (loc.block >= self.cfg.blockCount()) return;
        if (loc.member > self.cfg.blockValue(loc.block)) return;
        const index = self.offsets[loc.block] + loc.member;
        if (self.visited[index]) return;
        self.visited[index] = true;
        try self.work.append(allocator, loc);
    }

    fn makeReport(self: *Analysis, allocator: std.mem.Allocator) !Report {
        var blocks = std.ArrayList(Id).empty;
        errdefer blocks.deinit(allocator);
        var locations = std.ArrayList(Location).empty;
        errdefer locations.deinit(allocator);

        var block_id: Id = 0;
        while (block_id < self.cfg.blockCount()) : (block_id += 1) {
            const ref = self.cfg.blockRef(block_id);
            if (ref.node == ast.none) continue;

            const member_count = self.cfg.blockValue(block_id);
            const offset = self.offsets[block_id];
            var any_reachable = false;
            var state: usize = 0;
            while (state <= member_count) : (state += 1) {
                if (self.visited[offset + state]) {
                    any_reachable = true;
                    break;
                }
            }

            if (!any_reachable) {
                try blocks.append(allocator, block_id);
                continue;
            }

            const block = self.view.findBlock(ref) orelse return error.InvalidBlock;
            var member: usize = 0;
            while (member < member_count) : (member += 1) {
                if (self.visited[offset + member]) continue;
                const node_id = switch (block.values[member]) {
                    .node => |n| n.id,
                    .block => continue,
                };
                const kind = self.view.tree.kindAt(node_id);
                if (kind == .label or kind == .labeledStatement) continue;
                if (kind == .elseStatement and self.isCompanionElse(block, member)) continue;
                try locations.append(allocator, .{
                    .block = block_id,
                    .member = @intCast(member),
                    .node = node_id,
                });
            }
        }

        return .{
            .locations = try locations.toOwnedSlice(allocator),
            .unreachable_blocks = try blocks.toOwnedSlice(allocator),
        };
    }

    fn blockIdFor(self: *Analysis, block: AstBlock) ?Id {
        return self.block_map.get(blockKey(.{ .node = block.owner, .block = block.block_id }));
    }

    fn isIdentifier(self: *Analysis, id: ast.Id) bool {
        return switch (self.view.tree.kindAt(id)) {
            .identifier, .typeIdentifier => true,
            else => false,
        };
    }
};

fn blockKey(ref: cfg_node.BlockRef) u64 {
    return (@as(u64, ref.node) << 32) | ref.block;
}

fn childNode(n: AstNode, slot: usize) ?AstNode {
    if (slot >= n.children.len) return null;
    return switch (n.children[slot]) {
        .node => |child| child,
        .block => null,
    };
}

fn childBlock(n: AstNode, slot: usize) ?AstBlock {
    if (slot >= n.children.len) return null;
    return switch (n.children[slot]) {
        .block => |child| child,
        .node => null,
    };
}

pub fn checkUnreachable(
    allocator: std.mem.Allocator,
    cfg: *const cfg_mod.Cfg,
) !Report {
    var view = try cfg_ast.View.init(allocator, cfg.bonsai);
    defer view.deinit(allocator);

    var analysis = try Analysis.init(allocator, cfg, &view);
    defer analysis.deinit(allocator);

    try analysis.run(allocator);
    return analysis.makeReport(allocator);
}

fn finishFunction(tree: *bonsai.Bonsai, body_size: u32) !void {
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .function, .{}, ast.none_data, &.{ 0, body_size });
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .root, .{}, ast.none_data, &.{1});
}

fn startFunction(tree: *bonsai.Bonsai) !void {
    _ = try tree.appendIdentifier(std.testing.allocator, "f");
    _ = try tree.appendNone(std.testing.allocator);
}

fn expectUnreachableKinds(
    tree: *const bonsai.Bonsai,
    report: *const Report,
    kinds: []const ast.Kind,
) !void {
    try std.testing.expectEqual(kinds.len, report.locations.len);
    for (kinds, report.locations) |expected, location| {
        try std.testing.expectEqual(expected, tree.kindAt(location.node));
    }
}

test "unreachable after return" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, ast.none_data);
    _ = try tree.appendIdentifier(std.testing.allocator, "dead");
    try finishFunction(&tree, 2);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try expectUnreachableKinds(&tree, &report, &.{.identifier});
    try std.testing.expectEqual(@as(usize, 0), report.unreachable_blocks.len);
}

test "if with one returning branch leaves code reachable" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendIdentifier(std.testing.allocator, "c");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, ast.none_data);
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .ifStatement, .{}, ast.none_data, &.{1});
    _ = try tree.appendIdentifier(std.testing.allocator, "after");
    try finishFunction(&tree, 2);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 0), report.locations.len);
}

test "if with both branches returning leaves code unreachable" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendIdentifier(std.testing.allocator, "c");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, ast.none_data);
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .ifStatement, .{}, ast.none_data, &.{1});
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, ast.none_data);
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .elseStatement, .{}, ast.none_data, &.{1});
    _ = try tree.appendIdentifier(std.testing.allocator, "dead");
    try finishFunction(&tree, 3);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try expectUnreachableKinds(&tree, &report, &.{.identifier});
}

test "code after break is unreachable and after loop is reachable" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendIdentifier(std.testing.allocator, "cond");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .breakStatement, .{}, ast.none_data);
    _ = try tree.appendIdentifier(std.testing.allocator, "dead");
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .whileLoop, .{}, ast.none_data, &.{2});
    _ = try tree.appendIdentifier(std.testing.allocator, "after");
    try finishFunction(&tree, 2);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try expectUnreachableKinds(&tree, &report, &.{.identifier});
}

test "code after exhaustive switch is unreachable" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendIdentifier(std.testing.allocator, "1");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, ast.none_data);
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .caseStatement, .{}, ast.none_data, &.{1});
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, ast.none_data);
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .defaultCase, .{}, ast.none_data, &.{1});
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .switchStatement, .{}, ast.none_data, &.{2});
    _ = try tree.appendIdentifier(std.testing.allocator, "dead");
    try finishFunction(&tree, 2);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try expectUnreachableKinds(&tree, &report, &.{.identifier});
}

test "code after switch without default is reachable" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendIdentifier(std.testing.allocator, "x");
    _ = try tree.appendIdentifier(std.testing.allocator, "1");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendNode(std.testing.allocator, .returnStatement, .{}, ast.none_data);
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .caseStatement, .{}, ast.none_data, &.{1});
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .switchStatement, .{}, ast.none_data, &.{1});
    _ = try tree.appendIdentifier(std.testing.allocator, "after");
    try finishFunction(&tree, 2);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 0), report.locations.len);
}

test "goto skips code until its label" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendIdentifier(std.testing.allocator, "done");
    _ = try tree.appendNode(std.testing.allocator, .gotoStatement, .{}, ast.none_data);
    _ = try tree.appendIdentifier(std.testing.allocator, "dead");
    _ = try tree.appendIdentifier(std.testing.allocator, "done");
    _ = try tree.appendNode(std.testing.allocator, .label, .{}, ast.none_data);
    _ = try tree.appendIdentifier(std.testing.allocator, "after");
    try finishFunction(&tree, 4);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try expectUnreachableKinds(&tree, &report, &.{.identifier});
}

test "try catch keeps catch and following code reachable" {
    var tree = bonsai.Bonsai.init();
    defer tree.deinit(std.testing.allocator);

    try startFunction(&tree);
    _ = try tree.appendIdentifier(std.testing.allocator, "a");
    _ = try tree.appendNone(std.testing.allocator);
    _ = try tree.appendIdentifier(std.testing.allocator, "c");
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .catchClause, .{}, ast.none_data, &.{1});
    _ = try tree.appendNodeWithBlocks(std.testing.allocator, .tryStatement, .{}, ast.none_data, &.{ 1, 1, 0 });
    _ = try tree.appendIdentifier(std.testing.allocator, "after");
    try finishFunction(&tree, 2);
    try tree.validate();

    var cfg = try @import("cfg_build.zig").build(std.testing.allocator, &tree);
    defer cfg.deinit(std.testing.allocator);

    var report = try checkUnreachable(std.testing.allocator, &cfg);
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 0), report.locations.len);
}
