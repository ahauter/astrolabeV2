const std = @import("std");
const ast = @import("node.zig");
const bonsai = @import("bonsai.zig");
const cfg_node = @import("cfg_node.zig");
const cfg_mod = @import("cfg.zig");
const cfg_ast = @import("cfg_ast.zig");

const Cfg = cfg_mod.Cfg;
const Id = cfg_node.Id;
const EdgeKind = cfg_node.EdgeKind;
const Target = cfg_node.Target;
const none_id = cfg_node.none_id;
const none_block = cfg_node.none_block;

const Edge = struct {
    to: Id,
    kind: EdgeKind,
};

const Draft = std.ArrayList(Edge);

const AstValue = cfg_ast.AstValue;
const AstNode = cfg_ast.AstNode;
const AstBlock = cfg_ast.AstBlock;

const GotoPatch = struct {
    block: Id,
    edge_index: usize,
    name: []const u8,
};

const Completion = enum {
    resume_block,
    back,
    ret,
    none,
};

const Builder = struct {
    allocator: std.mem.Allocator,
    tree: *const bonsai.Bonsai,
    cfg: Cfg,
    drafts: std.ArrayList(Draft) = .empty,
    labels: std.StringHashMapUnmanaged(Target) = .empty,
    gotos: std.ArrayList(GotoPatch) = .empty,

    fn appendSynthetic(self: *Builder) !Id {
        return self.appendBlock(.{ .node = ast.none, .block = none_block });
    }

    fn appendBlock(self: *Builder, ref: cfg_node.BlockRef) !Id {
        const id = try self.cfg.appendBlock(ref);
        try self.drafts.append(self.allocator, .empty);
        return id;
    }

    fn addEdge(self: *Builder, from: Id, to: Id, kind: EdgeKind) !void {
        try self.drafts.items[from].append(self.allocator, .{ .to = to, .kind = kind });
    }

    fn addRelative(self: *Builder, from: Id, kind: EdgeKind) !void {
        try self.addEdge(from, none_id, kind);
    }

    fn deinitScratch(self: *Builder) void {
        for (self.drafts.items) |*draft| draft.deinit(self.allocator);
        self.drafts.deinit(self.allocator);
        self.labels.deinit(self.allocator);
        self.gotos.deinit(self.allocator);
    }

    fn run(self: *Builder, root_value: AstValue) anyerror!void {
        const root = switch (root_value) {
            .node => |n| n,
            .block => return error.InvalidTree,
        };
        if (self.tree.kindAt(root.id) != .root) return error.InvalidTree;

        if (self.childBlock(root, 0)) |body| {
            try self.buildFunction(ast.none, body);
            self.cfg.entry = self.cfg.functions.items[0].entry;
            self.cfg.exit = self.cfg.functions.items[0].exit;
        }

        try self.collectFunctions(root_value);
        try self.resolveGotos();
        try self.finalize();
    }

    fn buildFunction(self: *Builder, name: ast.Id, body: AstBlock) anyerror!void {
        const entry = try self.appendSynthetic();
        const exit = try self.appendSynthetic();
        const body_id = try self.lowerBlock(body, .ret);
        try self.addEdge(entry, body_id, .jump);
        try self.cfg.functions.append(self.allocator, .{
            .name = name,
            .ast = body.owner,
            .entry = entry,
            .exit = exit,
            .block_start = entry,
            .block_end = @intCast(self.cfg.blocks.len),
        });
    }

    fn collectFunctions(self: *Builder, value: AstValue) anyerror!void {
        switch (value) {
            .node => |n| {
                const kind = self.tree.kindAt(n.id);
                if (kind == .function or kind == .lambda) {
                    if (self.highestBlockChild(n)) |body| {
                        const name = if (self.childNode(n, 0)) |child|
                            if (self.isIdentifier(child.id)) child.id else ast.none
                        else
                            ast.none;
                        try self.buildFunction(name, body);
                    }
                }
                for (n.children) |child| try self.collectFunctions(child);
            },
            .block => |b| {
                for (b.values) |child| try self.collectFunctions(child);
            },
        }
    }

    fn lowerBlock(self: *Builder, block: AstBlock, completion: Completion) anyerror!Id {
        const id = try self.appendBlock(.{ .node = block.owner, .block = block.block_id });
        var member: usize = 0;
        while (member < block.values.len) {
            try self.lowerMember(id, block.values, &member);
        }

        switch (completion) {
            .resume_block => try self.addRelative(id, .resume_edge),
            .back => try self.addRelative(id, .back_edge),
            .ret => try self.addRelative(id, .return_edge),
            .none => {},
        }
        return id;
    }

    fn lowerMember(self: *Builder, block_id: Id, values: []AstValue, member: *usize) anyerror!void {
        const value = values[member.*];
        const n = switch (value) {
            .node => |node_value| node_value,
            .block => {
                member.* += 1;
                return;
            },
        };

        const kind = self.tree.kindAt(n.id);
        switch (kind) {
            .function, .lambda, .classDeclaration, .structDeclaration, .enumDeclaration, .interfaceDeclaration, .traitDeclaration => {
                member.* += 1;
            },
            .ifStatement => try self.lowerIf(block_id, n, values, member),
            .elseStatement => try self.lowerElse(block_id, n, member),
            .whileLoop, .doWhileLoop, .forLoop, .forEachLoop, .loop => {
                try self.lowerLoop(block_id, n, kind, member);
            },
            .switchStatement => try self.lowerSwitch(block_id, n, member),
            .tryStatement => try self.lowerTry(block_id, n, member),
            .returnStatement, .yieldStatement, .throwStatement => {
                try self.addRelative(block_id, .return_edge);
                member.* += 1;
            },
            .breakStatement => {
                try self.addRelative(block_id, .break_edge);
                member.* += 1;
            },
            .continueStatement => {
                try self.addRelative(block_id, .continue_edge);
                member.* += 1;
            },
            .gotoStatement => try self.lowerGoto(block_id, n, member),
            .label => try self.lowerLabel(block_id, n, member),
            .labeledStatement => try self.lowerLabeledStatement(block_id, n, member),
            .blockStatement, .blockExpression => {
                if (self.childBlock(n, 0)) |child| {
                    const child_id = try self.lowerBlock(child, .resume_block);
                    try self.addEdge(block_id, child_id, .jump);
                }
                member.* += 1;
            },
            else => {
                member.* += 1;
            },
        }
    }

    fn lowerIf(self: *Builder, block_id: Id, n: AstNode, values: []AstValue, member: *usize) anyerror!void {
        if (self.childBlock(n, 1)) |then_block| {
            const then_id = try self.lowerBlock(then_block, .resume_block);
            try self.addEdge(block_id, then_id, .true_branch);

            if (member.* + 1 < values.len) {
                const next = values[member.* + 1];
                if (next == .node and self.tree.kindAt(next.node.id) == .elseStatement) {
                    if (self.childBlock(next.node, 0)) |else_block| {
                        const else_id = try self.lowerBlock(else_block, .resume_block);
                        try self.addEdge(block_id, else_id, .false_branch);
                    } else {
                        try self.addRelative(block_id, .next_member);
                    }
                    member.* += 2;
                    return;
                }
            }

            try self.addRelative(block_id, .next_member);
            member.* += 1;
            return;
        }

        member.* += 1;
    }

    fn lowerElse(self: *Builder, block_id: Id, n: AstNode, member: *usize) anyerror!void {
        if (self.childBlock(n, 0)) |else_block| {
            const else_id = try self.lowerBlock(else_block, .resume_block);
            try self.addEdge(block_id, else_id, .jump);
        }
        member.* += 1;
    }

    fn lowerLoop(
        self: *Builder,
        block_id: Id,
        n: AstNode,
        kind: ast.Kind,
        member: *usize,
    ) anyerror!void {
        const body_slot: usize = switch (kind) {
            .whileLoop => 1,
            .doWhileLoop => 0,
            .forLoop => 3,
            .forEachLoop => 2,
            .loop => 1,
            else => unreachable,
        };

        // Future pass: unconditional loops with no break may omit the exit edge.
        if (self.childBlock(n, body_slot)) |body| {
            const body_id = try self.lowerBlock(body, .back);
            try self.addEdge(block_id, body_id, if (kind == .doWhileLoop) .jump else .true_branch);
        }

        try self.addRelative(block_id, .next_member);
        member.* += 1;
    }

    fn lowerSwitch(self: *Builder, block_id: Id, n: AstNode, member: *usize) anyerror!void {
        const body = self.childBlock(n, 1) orelse {
            member.* += 1;
            return;
        };

        var bodies = std.ArrayList(Id).empty;
        defer bodies.deinit(self.allocator);
        var has_default = false;

        for (body.values) |value| {
            const case_node = switch (value) {
                .node => |node_value| node_value,
                .block => continue,
            };
            const kind = self.tree.kindAt(case_node.id);
            switch (kind) {
                .caseStatement => {
                    if (self.childBlock(case_node, 1)) |case_body| {
                        const case_id = try self.lowerBlock(case_body, .none);
                        try self.addEdge(block_id, case_id, .case_edge);
                        try bodies.append(self.allocator, case_id);
                    }
                },
                .defaultCase => {
                    has_default = true;
                    if (self.childBlock(case_node, 0)) |default_body| {
                        const default_id = try self.lowerBlock(default_body, .none);
                        try self.addEdge(block_id, default_id, .default_edge);
                        try bodies.append(self.allocator, default_id);
                    }
                },
                else => {},
            }
        }

        if (bodies.items.len == 0) {
            try self.addRelative(block_id, .next_member);
        } else {
            if (!has_default) try self.addRelative(block_id, .next_member);
            for (bodies.items, 0..) |body_id, index| {
                if (index + 1 < bodies.items.len) {
                    try self.addEdge(body_id, bodies.items[index + 1], .jump);
                } else {
                    try self.addRelative(body_id, .resume_edge);
                }
            }
        }

        member.* += 1;
    }

    fn lowerTry(self: *Builder, block_id: Id, n: AstNode, member: *usize) anyerror!void {
        const try_block = self.childBlock(n, 0) orelse {
            member.* += 1;
            return;
        };
        const try_id = try self.lowerBlock(try_block, .none);

        var catches = std.ArrayList(Id).empty;
        defer catches.deinit(self.allocator);

        if (self.childBlock(n, 1)) |catch_block| {
            for (catch_block.values) |value| {
                const catch_node = switch (value) {
                    .node => |node_value| node_value,
                    .block => continue,
                };
                if (self.tree.kindAt(catch_node.id) != .catchClause) continue;
                if (self.childBlock(catch_node, 1)) |catch_body| {
                    const catch_id = try self.lowerBlock(catch_body, .none);
                    try catches.append(self.allocator, catch_id);
                }
            }
        }

        var finally_id: ?Id = null;
        if (self.childBlock(n, 2)) |finally_block| {
            if (finally_block.values.len > 0) {
                finally_id = try self.lowerBlock(finally_block, .resume_block);
            }
        }

        try self.addEdge(block_id, try_id, .jump);

        if (catches.items.len == 0) {
            if (finally_id) |handler| {
                try self.addEdge(try_id, handler, .exception_edge);
            }
        } else {
            for (catches.items) |catch_id| {
                try self.addEdge(try_id, catch_id, .exception_edge);
            }
        }

        if (finally_id) |finally_block_id| {
            try self.addEdge(try_id, finally_block_id, .jump);
            for (catches.items) |catch_id| {
                try self.addEdge(catch_id, finally_block_id, .jump);
            }
        } else {
            try self.addRelative(try_id, .resume_edge);
            for (catches.items) |catch_id| {
                try self.addRelative(catch_id, .resume_edge);
            }
        }

        member.* += 1;
    }

    fn lowerGoto(self: *Builder, block_id: Id, n: AstNode, member: *usize) anyerror!void {
        if (self.labelName(n)) |name| {
            if (self.labels.get(name)) |target| {
                const target_id = try self.cfg.appendTarget(target.block, target.member);
                try self.addEdge(block_id, target_id, .goto_edge);
            } else {
                try self.addEdge(block_id, none_id, .goto_edge);
                try self.gotos.append(self.allocator, .{
                    .block = block_id,
                    .edge_index = self.drafts.items[block_id].items.len - 1,
                    .name = name,
                });
            }
        }
        member.* += 1;
    }

    fn lowerLabeledStatement(self: *Builder, block_id: Id, n: AstNode, member: *usize) anyerror!void {
        if (self.labelName(n)) |name| {
            if (self.childBlock(n, 1)) |body| {
                const body_id = try self.lowerBlock(body, .resume_block);
                try self.addEdge(block_id, body_id, .jump);
                try self.labels.put(self.allocator, name, .{ .block = body_id, .member = 0 });
            }
        }
        member.* += 1;
    }

    fn lowerLabel(self: *Builder, block_id: Id, n: AstNode, member: *usize) anyerror!void {
        if (self.labelName(n)) |name| {
            try self.labels.put(self.allocator, name, .{
                .block = block_id,
                .member = @intCast(member.* + 1),
            });
        }
        member.* += 1;
    }

    fn resolveGotos(self: *Builder) anyerror!void {
        for (self.gotos.items) |patch| {
            const target = self.labels.get(patch.name) orelse return error.UnresolvedLabel;
            const target_id = try self.cfg.appendTarget(target.block, target.member);
            self.drafts.items[patch.block].items[patch.edge_index].to = target_id;
        }
    }

    fn finalize(self: *Builder) anyerror!void {
        var block_id: Id = 0;
        while (block_id < self.cfg.blocks.len) : (block_id += 1) {
            self.cfg.blocks.items(.edge_start)[block_id] = @intCast(self.cfg.successors.items.len);
            for (self.drafts.items[block_id].items) |edge| {
                try self.cfg.successors.append(self.allocator, edge.to);
                try self.cfg.edge_kinds.append(self.allocator, edge.kind);
            }
        }
        try self.cfg.validate();
    }

    fn labelName(self: *Builder, n: AstNode) ?[]const u8 {
        const child = self.childNode(n, 0) orelse return null;
        if (!self.isIdentifier(child.id)) return null;
        return self.tree.identifierValue(self.tree.dataAt(child.id));
    }

    fn isIdentifier(self: *Builder, id: ast.Id) bool {
        return switch (self.tree.kindAt(id)) {
            .identifier, .typeIdentifier => true,
            else => false,
        };
    }

    fn childNode(_: *Builder, n: AstNode, slot: usize) ?AstNode {
        if (slot >= n.children.len) return null;
        return switch (n.children[slot]) {
            .node => |child| child,
            .block => null,
        };
    }

    fn childBlock(_: *Builder, n: AstNode, slot: usize) ?AstBlock {
        if (slot >= n.children.len) return null;
        return switch (n.children[slot]) {
            .block => |child| child,
            .node => null,
        };
    }

    fn highestBlockChild(_: *Builder, n: AstNode) ?AstBlock {
        var slot: usize = n.children.len;
        while (slot > 0) {
            slot -= 1;
            if (n.children[slot] == .block) return n.children[slot].block;
        }
        return null;
    }
};

pub const blockMembers = cfg_ast.blockMembers;

pub fn build(allocator: std.mem.Allocator, tree: *const bonsai.Bonsai) !Cfg {
    var view = try cfg_ast.View.init(allocator, tree);
    defer view.deinit();

    var builder = Builder{
        .allocator = allocator,
        .tree = tree,
        .cfg = Cfg.init(allocator, tree),
    };
    defer builder.deinitScratch();
    errdefer builder.cfg.deinit();

    try builder.run(view.root);
    return builder.cfg;
}

test "nested if builds branch and resume edges" {
    var tree = bonsai.Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("f");
    _ = try tree.appendNone();

    _ = try tree.appendIdentifier("c");
    _ = try tree.appendIdentifier("t");
    _ = try tree.appendNodeWithBlocks(.ifStatement, .{}, ast.none_data, &.{1});
    _ = try tree.appendIdentifier("e");
    _ = try tree.appendNodeWithBlocks(.elseStatement, .{}, ast.none_data, &.{1});

    _ = try tree.appendNodeWithBlocks(.function, .{}, ast.none_data, &.{ 0, 2 });
    _ = try tree.appendNodeWithBlocks(.root, .{}, ast.none_data, &.{1});

    try tree.validate();

    var cfg = try build(std.testing.allocator, &tree);
    defer cfg.deinit();

    try cfg.validate();
    try std.testing.expectEqual(@as(usize, 2), cfg.functions.items.len);

    const function = cfg.functions.items[1];
    const body_id = cfg.successorsOf(function.entry)[0];
    const members = try blockMembers(std.testing.allocator, &tree, cfg.blockRef(body_id));
    defer std.testing.allocator.free(members);
    try std.testing.expectEqual(@as(usize, 2), members.len);

    const body_kinds = cfg.edgeKindsOf(body_id);
    try std.testing.expectEqual(@as(usize, 3), body_kinds.len);
    try std.testing.expectEqual(EdgeKind.true_branch, body_kinds[0]);
    try std.testing.expectEqual(EdgeKind.false_branch, body_kinds[1]);
    try std.testing.expectEqual(EdgeKind.return_edge, body_kinds[2]);

    const then_id = cfg.successorsOf(body_id)[0];
    const else_id = cfg.successorsOf(body_id)[1];
    try std.testing.expectEqual(EdgeKind.resume_edge, cfg.edgeKindsOf(then_id)[0]);
    try std.testing.expectEqual(EdgeKind.resume_edge, cfg.edgeKindsOf(else_id)[0]);
}

test "while body has back and break edges" {
    var tree = bonsai.Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("f");
    _ = try tree.appendNone();

    _ = try tree.appendIdentifier("cond");
    _ = try tree.appendNone();
    _ = try tree.appendNode(.breakStatement, .{}, ast.none_data);
    _ = try tree.appendNodeWithBlocks(.whileLoop, .{}, ast.none_data, &.{1});

    _ = try tree.appendNodeWithBlocks(.function, .{}, ast.none_data, &.{ 0, 1 });
    _ = try tree.appendNodeWithBlocks(.root, .{}, ast.none_data, &.{1});

    try tree.validate();

    var cfg = try build(std.testing.allocator, &tree);
    defer cfg.deinit();

    const function = cfg.functions.items[1];
    const body_id = cfg.successorsOf(function.entry)[0];
    const body_kinds = cfg.edgeKindsOf(body_id);
    try std.testing.expectEqual(EdgeKind.true_branch, body_kinds[0]);
    try std.testing.expectEqual(EdgeKind.next_member, body_kinds[1]);

    const loop_body_id = cfg.successorsOf(body_id)[0];
    try std.testing.expectEqual(EdgeKind.break_edge, cfg.edgeKindsOf(loop_body_id)[0]);
    try std.testing.expectEqual(EdgeKind.back_edge, cfg.edgeKindsOf(loop_body_id)[1]);
}

test "label and goto produce a target" {
    var tree = bonsai.Bonsai.init(std.testing.allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("f");
    _ = try tree.appendNone();

    _ = try tree.appendIdentifier("done");
    _ = try tree.appendNode(.label, .{}, ast.none_data);
    _ = try tree.appendIdentifier("done");
    _ = try tree.appendNode(.gotoStatement, .{}, ast.none_data);

    _ = try tree.appendNodeWithBlocks(.function, .{}, ast.none_data, &.{ 0, 2 });
    _ = try tree.appendNodeWithBlocks(.root, .{}, ast.none_data, &.{1});

    try tree.validate();

    var cfg = try build(std.testing.allocator, &tree);
    defer cfg.deinit();

    try std.testing.expectEqual(@as(usize, 1), cfg.targets.items.len);
    const function = cfg.functions.items[1];
    const body_id = cfg.successorsOf(function.entry)[0];
    const kinds = cfg.edgeKindsOf(body_id);
    var found_goto = false;
    for (kinds) |kind| {
        if (kind == .goto_edge) found_goto = true;
    }
    try std.testing.expect(found_goto);
}
