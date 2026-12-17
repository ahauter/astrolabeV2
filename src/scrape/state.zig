const std = @import("std");
const store = @import("store.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const default_suffixes = [_][]const u8{ ".go", ".mod", ".sum", ".py" };
pub const schema_version: u32 = 2;
const max_state_bytes = 64 * 1024 * 1024;

pub const Repo = struct {
    id: i64,
    tree_shas: std.ArrayList([]const u8) = .empty,
};

pub const State = struct {
    backing_allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    out_path: []const u8 = "",
    allowed_suffixes: std.ArrayList([]const u8) = .empty,
    repos: std.ArrayList(Repo) = .empty,
    ignored_legacy_credentials: bool = false,

    pub fn init(allocator: Allocator) State {
        return .{
            .backing_allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
    }

    pub fn deinit(self: *State) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn alloc(self: *State) Allocator {
        return self.arena.allocator();
    }

    /// Load state from disk. A missing file yields a fresh state with the
    /// default suffix filters. Both the legacy Go schema (PascalCase repository
    /// fields, `allowed_paths`, `api_key`) and the current schema are accepted.
    pub fn load(allocator: Allocator, io: Io, path: []const u8) !State {
        var state = State.init(allocator);
        errdefer state.deinit();

        const data = std.Io.Dir.cwd().readFileAlloc(
            io,
            path,
            allocator,
            .limited(max_state_bytes),
        ) catch |err| switch (err) {
            error.FileNotFound => {
                try state.installDefaultSuffixes();
                return state;
            },
            else => return err,
        };
        defer allocator.free(data);

        const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch {
            return error.InvalidState;
        };
        defer parsed.deinit();

        try state.loadValue(parsed.value);
        if (state.allowed_suffixes.items.len == 0) try state.installDefaultSuffixes();
        return state;
    }

    fn loadValue(self: *State, value: std.json.Value) !void {
        if (value != .object) return error.InvalidState;
        const root = value.object;
        const a = self.alloc();

        if (getAny(root, &.{"api_key"})) |key| {
            switch (key) {
                .null => {},
                .string => |s| if (s.len > 0) {
                    self.ignored_legacy_credentials = true;
                },
                else => {},
            }
        }

        if (getAny(root, &.{"out_path"})) |out| {
            switch (out) {
                .string => |s| self.out_path = try a.dupe(u8, s),
                .null => {},
                else => return error.InvalidState,
            }
        }

        if (getAny(root, &.{ "allowed_suffixes", "allowed_paths" })) |allowed| {
            switch (allowed) {
                .array => |arr| {
                    for (arr.items) |item| {
                        switch (item) {
                            .string => |s| try self.allowed_suffixes.append(a, try a.dupe(u8, s)),
                            else => return error.InvalidState,
                        }
                    }
                },
                .null => {},
                else => return error.InvalidState,
            }
        }

        if (getAny(root, &.{"seen_repos"})) |seen| {
            switch (seen) {
                .array => |arr| {
                    for (arr.items) |item| try self.loadRepo(item);
                },
                .null => {},
                else => return error.InvalidState,
            }
        }
    }

    fn loadRepo(self: *State, value: std.json.Value) !void {
        if (value != .object) return error.InvalidState;
        const obj = value.object;
        const a = self.alloc();

        const id_value = getAny(obj, &.{ "id", "Id" }) orelse return error.InvalidState;
        const id: i64 = switch (id_value) {
            .integer => |i| i,
            else => return error.InvalidState,
        };

        var repo: Repo = .{ .id = id };
        if (getAny(obj, &.{ "tree_shas", "Commits" })) |shas| {
            switch (shas) {
                .null => {},
                .array => |arr| {
                    for (arr.items) |item| {
                        switch (item) {
                            .string => |s| try repo.tree_shas.append(a, try a.dupe(u8, s)),
                            else => return error.InvalidState,
                        }
                    }
                },
                else => return error.InvalidState,
            }
        }
        try self.repos.append(a, repo);
    }

    fn installDefaultSuffixes(self: *State) !void {
        self.allowed_suffixes = .empty;
        const a = self.alloc();
        for (default_suffixes) |suffix| {
            try self.allowed_suffixes.append(a, suffix);
        }
    }

    /// Apply command-line configuration. An explicit suffix list replaces the
    /// one loaded from state; otherwise loaded defaults are retained.
    pub fn configure(
        self: *State,
        out_path: []const u8,
        allowed_suffixes: ?[]const []const u8,
    ) !void {
        const a = self.alloc();
        self.out_path = try a.dupe(u8, out_path);

        if (allowed_suffixes) |suffixes| {
            self.allowed_suffixes = .empty;
            for (suffixes) |suffix| {
                try self.allowed_suffixes.append(a, try a.dupe(u8, suffix));
            }
        }
        if (self.allowed_suffixes.items.len == 0) try self.installDefaultSuffixes();
    }

    fn findRepo(self: *State, repo_id: i64) ?*Repo {
        for (self.repos.items) |*repo| {
            if (repo.id == repo_id) return repo;
        }
        return null;
    }

    pub fn isComplete(self: *State, repo_id: i64, tree_sha: []const u8) bool {
        const repo = self.findRepo(repo_id) orelse return false;
        for (repo.tree_shas.items) |sha| {
            if (std.mem.eql(u8, sha, tree_sha)) return true;
        }
        return false;
    }

    /// Record a fully downloaded tree SHA. Returns true when state changed.
    pub fn markComplete(self: *State, repo_id: i64, tree_sha: []const u8) !bool {
        const a = self.alloc();
        if (self.findRepo(repo_id)) |repo| {
            for (repo.tree_shas.items) |sha| {
                if (std.mem.eql(u8, sha, tree_sha)) return false;
            }
            try repo.tree_shas.append(a, try a.dupe(u8, tree_sha));
            return true;
        }

        var repo: Repo = .{ .id = repo_id };
        try repo.tree_shas.append(a, try a.dupe(u8, tree_sha));
        try self.repos.append(a, repo);
        return true;
    }

    /// Serialize state in schema version 2 and atomically replace `path`.
    /// Credentials are intentionally never written.
    pub fn save(self: *const State, io: Io, path: []const u8) !void {
        var out: std.Io.Writer.Allocating = .init(self.backing_allocator);
        defer out.deinit();

        var json: std.json.Stringify = .{
            .writer = &out.writer,
            .options = .{ .whitespace = .indent_2 },
        };

        try json.beginObject();

        try json.objectField("schema_version");
        try json.write(schema_version);

        try json.objectField("out_path");
        try json.write(self.out_path);

        try json.objectField("allowed_suffixes");
        try json.beginArray();
        for (self.allowed_suffixes.items) |suffix| try json.write(suffix);
        try json.endArray();

        try json.objectField("seen_repos");
        try json.beginArray();
        for (self.repos.items) |repo| {
            try json.beginObject();
            try json.objectField("id");
            try json.write(repo.id);
            try json.objectField("tree_shas");
            try json.beginArray();
            for (repo.tree_shas.items) |sha| try json.write(sha);
            try json.endArray();
            try json.endObject();
        }
        try json.endArray();

        try json.endObject();
        try out.writer.writeByte('\n');

        try store.writeFileAtomic(io, self.backing_allocator, path, out.written());
    }
};

fn getAny(obj: std.json.ObjectMap, names: []const []const u8) ?std.json.Value {
    for (names) |name| {
        if (obj.get(name)) |value| return value;
    }
    return null;
}

test "loads legacy Go state and ignores credentials" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(dir_path);
    const state_path = try std.fs.path.join(allocator, &.{ dir_path, "state.json" });
    defer allocator.free(state_path);

    const legacy =
        \\{
        \\  "api_key": "not-a-real-token",
        \\  "seen_repos": [
        \\    {"Id": 7, "Commits": ["tree-1", "tree-2"]},
        \\    {"Id": 8, "Commits": null}
        \\  ],
        \\  "out_path": "legacy-out",
        \\  "allowed_paths": [".go", ".mod"]
        \\}
    ;
    try store.writeFileAtomic(io, allocator, state_path, legacy);

    var state = try State.load(allocator, io, state_path);
    defer state.deinit();

    try std.testing.expect(state.ignored_legacy_credentials);
    try std.testing.expectEqualStrings("legacy-out", state.out_path);
    try std.testing.expectEqual(@as(usize, 2), state.allowed_suffixes.items.len);
    try std.testing.expectEqualStrings(".go", state.allowed_suffixes.items[0]);
    try std.testing.expectEqualStrings(".mod", state.allowed_suffixes.items[1]);
    try std.testing.expect(state.isComplete(7, "tree-1"));
    try std.testing.expect(state.isComplete(7, "tree-2"));
    try std.testing.expect(!state.isComplete(7, "tree-3"));
    try std.testing.expect(!state.isComplete(8, "tree-1"));
}

test "fresh state gets defaults and saves without legacy fields" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(dir_path);
    const missing_path = try std.fs.path.join(allocator, &.{ dir_path, "missing.json" });
    defer allocator.free(missing_path);
    const saved_path = try std.fs.path.join(allocator, &.{ dir_path, "saved.json" });
    defer allocator.free(saved_path);

    var state = try State.load(allocator, io, missing_path);
    defer state.deinit();

    try std.testing.expectEqual(@as(usize, 4), state.allowed_suffixes.items.len);
    try state.configure("out-dir", null);
    try std.testing.expectEqual(@as(usize, 4), state.allowed_suffixes.items.len);
    try std.testing.expect(try state.markComplete(1, "tree-a"));
    try std.testing.expect(!try state.markComplete(1, "tree-a"));

    try state.save(io, saved_path);
    const written = try std.Io.Dir.cwd().readFileAlloc(io, saved_path, allocator, .limited(1024 * 1024));
    defer allocator.free(written);
    try std.testing.expect(std.mem.indexOf(u8, written, "\"schema_version\": 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, written, "api_key") == null);
    try std.testing.expect(std.mem.indexOf(u8, written, "tree_shas") != null);

    var loaded = try State.load(allocator, io, saved_path);
    defer loaded.deinit();
    try std.testing.expect(loaded.isComplete(1, "tree-a"));
    try std.testing.expect(!loaded.ignored_legacy_credentials);
    try std.testing.expectEqualStrings("out-dir", loaded.out_path);
}
