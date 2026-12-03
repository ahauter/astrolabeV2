const std = @import("std");
const z = @import("z");
const ts = @import("tree-sitter");

extern fn tree_sitter_go() callconv(.c) *const ts.Language;

const default_path =
    "../data/go/ollama/175a3cfd685552e57f9b07ffdf797664e948456b/format/format.go";

const Conversion = struct {
    bonsai: z.Bonsai,
    has_error: bool,
};

fn convertGo(allocator: std.mem.Allocator, source: []const u8) !Conversion {
    const language = tree_sitter_go();
    defer language.destroy();

    const parser = ts.Parser.create();
    defer parser.destroy();
    try parser.setLanguage(language);

    const tree = parser.parseString(source, null) orelse return error.ParseFailed;
    defer tree.destroy();

    return .{
        .bonsai = try z.tree_sitter.fromTree(allocator, tree, source, .{}),
        .has_error = tree.rootNode().hasError(),
    };
}

fn unknownKindCount(bonsai: *const z.Bonsai) usize {
    var total: usize = 0;
    var i: usize = 0;
    while (i < bonsai.nodeCount()) : (i += 1) {
        const id: z.node.Id = @intCast(i);
        if (bonsai.kindAt(id) == .unknown) total += 1;
    }
    return total;
}

fn countKind(bonsai: *const z.Bonsai, kind: z.Kind) usize {
    var total: usize = 0;
    var i: usize = 0;
    while (i < bonsai.nodeCount()) : (i += 1) {
        const id: z.node.Id = @intCast(i);
        if (bonsai.kindAt(id) == kind) total += 1;
    }
    return total;
}

fn reportUnknownKinds(bonsai: *const z.Bonsai, allocator: std.mem.Allocator) !void {
    var counts = std.StringHashMap(usize).init(allocator);
    defer counts.deinit();

    var i: usize = 0;
    while (i < bonsai.nodeCount()) : (i += 1) {
        const id: z.node.Id = @intCast(i);
        if (bonsai.kindAt(id) != .unknown) continue;

        const name = bonsai.opaqueKindValue(bonsai.dataAt(id));
        const entry = try counts.getOrPut(name);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        entry.value_ptr.* += 1;
    }

    var total: usize = 0;
    var total_iter = counts.valueIterator();
    while (total_iter.next()) |count| total += count.*;

    std.debug.print("Unknown kinds: {d}\n", .{total});

    var iter = counts.iterator();
    while (iter.next()) |entry| {
        std.debug.print("  {s}: {d}\n", .{ entry.key_ptr.*, entry.value_ptr.* });
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args.deinit();

    _ = args.next();
    const path = args.next() orelse default_path;

    const source = try std.Io.Dir.cwd().readFileAlloc(
        init.io,
        path,
        allocator,
        .limited(64 * 1024 * 1024),
    );
    defer allocator.free(source);

    var result = try convertGo(allocator, source);
    defer result.bonsai.deinit();

    std.debug.print("File: {s}\n", .{path});
    std.debug.print("Parse errors: {}\n", .{result.has_error});
    std.debug.print(
        "Bonsai: {d} nodes, {d} block sizes\n",
        .{ result.bonsai.nodeCount(), result.bonsai.blockCount() },
    );

    try reportUnknownKinds(&result.bonsai, allocator);
}

test "go source to bonsai" {
    const source =
        \\package main
        \\func main() {
        \\    x := 1 + 2
        \\    _ = x
        \\}
    ;

    var result = try convertGo(std.testing.allocator, source);
    defer result.bonsai.deinit();

    try std.testing.expect(!result.has_error);
    try std.testing.expect(result.bonsai.nodeCount() > 0);
    try std.testing.expectEqual(@as(usize, 0), unknownKindCount(&result.bonsai));
    try result.bonsai.validate();
}

test "go test fixture converts without unknown kinds" {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "test_files/test.go",
        std.testing.allocator,
        .limited(1024 * 1024),
    );
    defer std.testing.allocator.free(source);

    var result = try convertGo(std.testing.allocator, source);
    defer result.bonsai.deinit();

    try std.testing.expect(!result.has_error);
    try std.testing.expectEqual(@as(usize, 0), unknownKindCount(&result.bonsai));
    try result.bonsai.validate();

    const expected_kinds = [_]z.Kind{
        .function,
        .forEachLoop,
        .switchStatement,
        .caseStatement,
        .goStatement,
        .sendStatement,
        .receiveStatement,
        .labeledStatement,
        .pointerType,
        .arrayType,
        .sliceType,
        .mapType,
        .channelType,
        .functionType,
        .genericType,
        .compositeLiteral,
    };

    for (expected_kinds) |kind| {
        try std.testing.expect(countKind(&result.bonsai, kind) > 0);
    }
}
