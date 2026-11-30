const std = @import("std");
const z = @import("z");
const node = z.node;
const Bonsai = z.Bonsai;

pub fn main(_: std.process.Init) !void {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    var tree = Bonsai.init(allocator);
    defer tree.deinit();

    _ = try tree.appendIdentifier("main");
    _ = try tree.appendNone();
    _ = try tree.appendNodeWithBlocks(
        .function,
        .{ .is_public = true },
        node.none_data,
        &.{ 0, 0 },
    );
    _ = try tree.appendNodeWithBlocks(.root, .{}, node.none_data, &.{1});

    try tree.validate();

    std.debug.print(
        "Bonsai: {d} nodes, {d} block sizes\n",
        .{ tree.nodeCount(), tree.blockCount() },
    );
}
