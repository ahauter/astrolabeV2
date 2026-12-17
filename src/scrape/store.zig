const std = @import("std");

const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const PathError = error{
    UnsafePath,
};

/// Reject a single path component coming from an API response.
pub fn validateComponent(component: []const u8) PathError!void {
    if (component.len == 0) return error.UnsafePath;
    if (std.mem.eql(u8, component, ".") or std.mem.eql(u8, component, "..")) {
        return error.UnsafePath;
    }
    if (std.mem.indexOfAny(u8, component, "/\\\x00") != null) return error.UnsafePath;
}

/// Validate a repository-relative path returned by GitHub's tree API.
/// Only forward-slash separated paths with ordinary components are accepted.
pub fn validateRelativePath(path: []const u8) PathError!void {
    if (path.len == 0) return error.UnsafePath;
    if (path[0] == '/') return error.UnsafePath;
    if (std.mem.indexOfAny(u8, path, "\\\x00") != null) return error.UnsafePath;

    var parts = std.mem.splitScalar(u8, path, '/');
    while (parts.next()) |part| {
        if (part.len == 0) return error.UnsafePath;
        try validateComponent(part);
    }
}

/// Write `data` to `dest_path` via a temporary file in the same directory and
/// an atomic rename. The parent directory is created if necessary.
pub fn writeFileAtomic(
    io: Io,
    allocator: Allocator,
    dest_path: []const u8,
    data: []const u8,
) !void {
    if (dest_path.len == 0) return error.UnsafePath;

    if (std.fs.path.dirname(dest_path)) |parent| {
        if (parent.len > 0) {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
    }

    var nonce_bytes: [8]u8 = undefined;
    io.random(&nonce_bytes);
    const nonce = std.mem.readInt(u64, &nonce_bytes, .little);
    const temp_path = try std.fmt.allocPrint(allocator, "{s}.tmp-{x}", .{ dest_path, nonce });
    defer allocator.free(temp_path);

    var committed = false;
    defer if (!committed) {
        std.Io.Dir.cwd().deleteFile(io, temp_path) catch {};
    };

    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = temp_path,
        .data = data,
    });
    try std.Io.Dir.cwd().rename(temp_path, std.Io.Dir.cwd(), dest_path, io);
    committed = true;
}

/// Write one downloaded repository file below
/// `<out_dir>/<repo_name>/<tree_sha>/<relative_path>`.
pub fn writeTreeFile(
    io: Io,
    allocator: Allocator,
    out_dir: []const u8,
    repo_name: []const u8,
    tree_sha: []const u8,
    relative_path: []const u8,
    data: []const u8,
) !void {
    try validateComponent(repo_name);
    try validateComponent(tree_sha);
    try validateRelativePath(relative_path);

    const dest_path = try std.fs.path.join(allocator, &.{
        out_dir,
        repo_name,
        tree_sha,
        relative_path,
    });
    defer allocator.free(dest_path);

    try writeFileAtomic(io, allocator, dest_path, data);
}

test "reject unsafe relative paths" {
    try validateRelativePath("src/main.go");
    try validateRelativePath(".github/workflows/ci.yml");

    try std.testing.expectError(error.UnsafePath, validateRelativePath(""));
    try std.testing.expectError(error.UnsafePath, validateRelativePath("/etc/passwd"));
    try std.testing.expectError(error.UnsafePath, validateRelativePath("../secret.go"));
    try std.testing.expectError(error.UnsafePath, validateRelativePath("src/../../secret.go"));
    try std.testing.expectError(error.UnsafePath, validateRelativePath("src//main.go"));
    try std.testing.expectError(error.UnsafePath, validateRelativePath("src/./main.go"));
    try std.testing.expectError(error.UnsafePath, validateRelativePath("src\\main.go"));
    try std.testing.expectError(error.UnsafePath, validateRelativePath("src/main.go\x00.txt"));
}

test "reject unsafe path components" {
    try validateComponent("repo-name");
    try std.testing.expectError(error.UnsafePath, validateComponent(""));
    try std.testing.expectError(error.UnsafePath, validateComponent("."));
    try std.testing.expectError(error.UnsafePath, validateComponent(".."));
    try std.testing.expectError(error.UnsafePath, validateComponent("a/b"));
}

test "atomic write creates directories and replaces files" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const base = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer std.testing.allocator.free(base);

    const dest = try std.fs.path.join(std.testing.allocator, &.{ base, "repo", "sha", "a", "b.go" });
    defer std.testing.allocator.free(dest);

    try writeFileAtomic(io, std.testing.allocator, dest, "first\n");
    const first = try std.Io.Dir.cwd().readFileAlloc(io, dest, std.testing.allocator, .limited(1024));
    defer std.testing.allocator.free(first);
    try std.testing.expectEqualStrings("first\n", first);

    try writeFileAtomic(io, std.testing.allocator, dest, "second\n");
    const second = try std.Io.Dir.cwd().readFileAlloc(io, dest, std.testing.allocator, .limited(1024));
    defer std.testing.allocator.free(second);
    try std.testing.expectEqualStrings("second\n", second);
}
