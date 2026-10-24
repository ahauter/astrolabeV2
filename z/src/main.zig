const std = @import("std");
const Io = std.Io;
const z = @import("z");
const Node = @import("./node.zig").Node;
const n = @import("./node.zig");

pub fn main(_: std.process.Init) !void {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    std.debug.print("All your {s} are belong to us.\n", .{"codebase"});
    const tmp_node = try allocator.create(Node);
    //defer allocator.destroy(tmp_node);
    tmp_node.* = .{
        .expression = .{},
    };
    const node: Node =  .{
        .ifStatement = .{
            .condition = tmp_node,
            .block = tmp_node,
        },
    };
    std.debug.print("Node kind is {}\n", .{node});
}

