const std = @import("std");
const api = @import("api.zig");
const client_mod = @import("client.zig");
const state_mod = @import("state.zig");
const store = @import("store.zig");
const Cancel = @import("cancel.zig").Cancel;

const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const Config = struct {
    out_dir: []const u8,
    language: []const u8,
    license: []const u8 = "mit",
    workers: usize = 4,
    max_pages: usize = 10,
    api_base: []const u8 = "https://api.github.com",
    client: client_mod.Config = .{},
};

const Work = struct {
    allocator: Allocator,
    io: Io,
    client: *client_mod.Client,
    state: *state_mod.State,
    state_path: []const u8,
    cancel: *Cancel,
    out_dir: []const u8,
    suffix_filters: []const []const u8,
    repos: []const api.RepoItem,
    state_mutex: Io.Mutex = .init,
    next_index: std.atomic.Value(usize) = .init(0),
    errors: std.atomic.Value(usize) = .init(0),

    fn isComplete(self: *Work, repo_id: i64, tree_sha: []const u8) bool {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        return self.state.isComplete(repo_id, tree_sha);
    }

    fn markComplete(self: *Work, repo_id: i64, tree_sha: []const u8) !void {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        if (try self.state.markComplete(repo_id, tree_sha)) {
            try self.state.save(self.io, self.state_path);
        }
    }
};

pub const Runner = struct {
    allocator: Allocator,
    io: Io,
    state: *state_mod.State,
    state_path: []const u8,
    client: *client_mod.Client,
    cancel: *Cancel,
    config: Config,

    pub fn init(
        allocator: Allocator,
        io: Io,
        state: *state_mod.State,
        state_path: []const u8,
        client: *client_mod.Client,
        cancel: *Cancel,
        config: Config,
    ) Runner {
        return .{
            .allocator = allocator,
            .io = io,
            .state = state,
            .state_path = state_path,
            .client = client,
            .cancel = cancel,
            .config = config,
        };
    }

    pub fn run(self: *Runner) !void {
        var search_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer search_arena.deinit();
        const search_alloc = search_arena.allocator();

        var repos: std.ArrayList(api.RepoItem) = .empty;
        defer repos.deinit(self.allocator);

        var next_url: ?[]u8 = try api.buildSearchUrl(
            self.allocator,
            self.config.api_base,
            self.config.license,
            self.config.language,
            1,
        );
        defer if (next_url) |url| self.allocator.free(url);

        var page: usize = 0;
        while (next_url != null) {
            if (page >= self.config.max_pages) {
                std.log.warn("search page limit reached ({d})", .{self.config.max_pages});
                break;
            }
            try self.cancel.check();

            const url = next_url.?;
            next_url = null;
            defer self.allocator.free(url);

            var response = try self.client.get(self.allocator, url);
            defer response.deinit(self.allocator);

            const parsed = api.parseJson(
                api.RepoSearchResponse,
                search_alloc,
                response.body,
            ) catch |err| {
                std.log.err("failed to parse repository search response: {s}", .{@errorName(err)});
                return err;
            };

            if (response.next_url) |link| {
                next_url = try self.allocator.dupe(u8, link);
            }

            for (parsed.items) |item| try repos.append(self.allocator, item);

            page += 1;
            std.log.info(
                "search page {d}: found {d} repositories (reported total {d})",
                .{ page, parsed.items.len, parsed.total_count },
            );
            if (parsed.incomplete_results) {
                std.log.warn("GitHub reported incomplete search results for page {d}", .{page});
            }
            if (parsed.items.len == 0) break;
        }

        std.log.info("collected {d} repositories to inspect", .{repos.items.len});
        if (repos.items.len == 0) return;

        var work: Work = .{
            .allocator = self.allocator,
            .io = self.io,
            .client = self.client,
            .state = self.state,
            .state_path = self.state_path,
            .cancel = self.cancel,
            .out_dir = self.config.out_dir,
            .suffix_filters = self.state.allowed_suffixes.items,
            .repos = repos.items,
        };

        const worker_count = @min(self.config.workers, repos.items.len);
        var group: Io.Group = .init;
        defer group.cancel(self.io);

        var launched: usize = 0;
        while (launched < worker_count) : (launched += 1) {
            group.concurrent(self.io, workerMain, .{&work}) catch |err| switch (err) {
                error.ConcurrencyUnavailable => {
                    std.log.warn("threaded concurrency unavailable; running workers sequentially", .{});
                    workerMain(&work);
                    break;
                },
            };
        }

        group.await(self.io) catch |err| switch (err) {
            error.Canceled => {
                self.cancel.set();
                return error.Canceled;
            },
        };

        if (self.cancel.isSet()) return error.Canceled;

        const error_count = work.errors.load(.acquire);
        if (error_count > 0) {
            std.log.warn("{d} repositories failed; see log above", .{error_count});
        }
    }
};

fn workerMain(work: *Work) void {
    while (true) {
        if (work.cancel.isSet()) return;

        const index = work.next_index.fetchAdd(1, .monotonic);
        if (index >= work.repos.len) return;

        const repo = work.repos[index];
        std.log.info("processing repo {s} (id {d})", .{ repo.name, repo.id });

        processRepo(work, repo) catch |err| switch (err) {
            error.Canceled => return,
            else => {
                std.log.err("repo {s} failed: {s}", .{ repo.name, @errorName(err) });
                _ = work.errors.fetchAdd(1, .monotonic);
            },
        };
    }
}

fn processRepo(work: *Work, repo: api.RepoItem) !void {
    store.validateComponent(repo.name) catch {
        std.log.err("refusing unsafe repository name from API", .{});
        return error.UnsafePath;
    };

    const branches_url = api.stripUrlTemplate(repo.branches_url);
    if (branches_url.len == 0) return error.MissingBranchesUrl;

    var response = try work.client.get(work.allocator, branches_url);
    defer response.deinit(work.allocator);

    var arena_state = std.heap.ArenaAllocator.init(work.allocator);
    defer arena_state.deinit();

    const branches = api.parseJson(
        []api.BranchInfo,
        arena_state.allocator(),
        response.body,
    ) catch |err| {
        std.log.err("failed to parse branches for {s}: {s}", .{ repo.name, @errorName(err) });
        return err;
    };

    std.log.info("repo {s}: {d} branches", .{ repo.name, branches.len });
    for (branches) |branch| {
        try work.cancel.check();
        processBranch(work, repo, branch) catch |err| switch (err) {
            error.Canceled,
            error.OutOfMemory,
            error.StateSaveFailed,
            => return err,
            else => std.log.warn(
                "branch {s} of {s} failed: {s}",
                .{ branch.name, repo.name, @errorName(err) },
            ),
        };
    }
}

fn processBranch(work: *Work, repo: api.RepoItem, branch: api.BranchInfo) !void {
    if (branch.commit.url.len == 0) return;

    const allocator = work.allocator;

    var commit_response = work.client.get(allocator, branch.commit.url) catch |err| {
        if (err == error.Canceled or err == error.OutOfMemory) return err;
        std.log.warn(
            "failed to fetch commit {s} for {s}: {s}",
            .{ branch.commit.sha, repo.name, @errorName(err) },
        );
        return;
    };
    defer commit_response.deinit(allocator);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const commit = api.parseJson(api.CommitResponse, arena, commit_response.body) catch |err| {
        std.log.warn(
            "failed to parse commit {s} for {s}: {s}",
            .{ branch.commit.sha, repo.name, @errorName(err) },
        );
        return;
    };

    const tree_sha = commit.commit.tree.sha;
    const tree_url = commit.commit.tree.url;
    if (tree_sha.len == 0 or tree_url.len == 0) {
        std.log.warn("commit {s} for {s} has no tree reference", .{ branch.commit.sha, repo.name });
        return;
    }

    store.validateComponent(tree_sha) catch {
        std.log.err("refusing unsafe tree SHA for {s}", .{repo.name});
        return;
    };

    if (work.isComplete(repo.id, tree_sha)) {
        std.log.info("skipping completed tree {s} for {s}", .{ tree_sha, repo.name });
        return;
    }

    const recursive_url = api.withRecursiveQuery(allocator, tree_url) catch |err| {
        if (err == error.OutOfMemory) return err;
        std.log.warn("failed to build tree URL for {s}: {s}", .{ repo.name, @errorName(err) });
        return;
    };
    defer allocator.free(recursive_url);

    var tree_response = work.client.get(allocator, recursive_url) catch |err| {
        if (err == error.Canceled or err == error.OutOfMemory) return err;
        std.log.warn(
            "failed to fetch tree {s} for {s}: {s}",
            .{ tree_sha, repo.name, @errorName(err) },
        );
        return;
    };
    defer tree_response.deinit(allocator);

    const tree = api.parseJson(api.TreeResponse, arena, tree_response.body) catch |err| {
        std.log.warn(
            "failed to parse tree {s} for {s}: {s}",
            .{ tree_sha, repo.name, @errorName(err) },
        );
        return;
    };

    if (tree.truncated) {
        std.log.err(
            "tree {s} for {s} is truncated; refusing to record it as complete",
            .{ tree_sha, repo.name },
        );
        return;
    }

    std.log.info(
        "downloading tree {s} for {s} ({d} entries)",
        .{ tree_sha, repo.name, tree.tree.len },
    );

    var failed = false;
    for (tree.tree) |entry| {
        try work.cancel.check();
        if (!std.mem.eql(u8, entry.type, "blob")) continue;
        if (!isAllowed(work.suffix_filters, entry.path)) continue;

        downloadBlob(work, repo, tree_sha, entry) catch |err| switch (err) {
            error.Canceled,
            error.OutOfMemory,
            => return err,
            else => {
                std.log.warn(
                    "failed to download {s} from {s} tree {s}: {s}",
                    .{ entry.path, repo.name, tree_sha, @errorName(err) },
                );
                failed = true;
                break;
            },
        };
    }

    if (failed) {
        std.log.warn(
            "tree {s} for {s} left incomplete for a future run",
            .{ tree_sha, repo.name },
        );
        return;
    }

    work.markComplete(repo.id, tree_sha) catch |err| {
        std.log.err(
            "failed to persist completed tree {s} for {s}: {s}",
            .{ tree_sha, repo.name, @errorName(err) },
        );
        return error.StateSaveFailed;
    };
    std.log.info("completed tree {s} for {s}", .{ tree_sha, repo.name });
}

fn downloadBlob(
    work: *Work,
    repo: api.RepoItem,
    tree_sha: []const u8,
    entry: api.TreeEntry,
) !void {
    if (entry.url.len == 0) return error.MissingBlobUrl;

    const allocator = work.allocator;

    var blob_arena_state = std.heap.ArenaAllocator.init(allocator);
    defer blob_arena_state.deinit();

    var response = try work.client.get(allocator, entry.url);
    defer response.deinit(allocator);

    const blob = try api.parseJson(
        api.BlobResponse,
        blob_arena_state.allocator(),
        response.body,
    );
    if (!std.mem.eql(u8, blob.encoding, "base64")) return error.UnsupportedBlobEncoding;

    const data = try api.decodeBlobContent(allocator, blob.content);
    defer allocator.free(data);

    if (blob.size >= 0 and data.len != @as(usize, @intCast(blob.size))) {
        return error.BlobSizeMismatch;
    }

    try store.writeTreeFile(
        work.io,
        allocator,
        work.out_dir,
        repo.name,
        tree_sha,
        entry.path,
        data,
    );
}

fn isAllowed(suffixes: []const []const u8, path: []const u8) bool {
    for (suffixes) |suffix| {
        if (std.mem.endsWith(u8, path, suffix)) return true;
    }
    return false;
}

test "suffix filtering" {
    const defaults = state_mod.default_suffixes[0..];
    try std.testing.expect(isAllowed(defaults, "main.go"));
    try std.testing.expect(isAllowed(defaults, "go.mod"));
    try std.testing.expect(isAllowed(defaults, "go.sum"));
    try std.testing.expect(isAllowed(defaults, "tool.py"));
    try std.testing.expect(!isAllowed(defaults, "README.md"));
    try std.testing.expect(!isAllowed(defaults, "main.zig"));
}

const MockServer = struct {
    server: std.Io.net.Server,
    io: Io,
    responses: MockResponses,
    requests: std.atomic.Value(usize) = .init(0),
    tree_requests: std.atomic.Value(usize) = .init(0),
    blob_requests: std.atomic.Value(usize) = .init(0),
    saw_auth: std.atomic.Value(bool) = .init(false),
    blob_failures_remaining: std.atomic.Value(usize) = .init(0),

    fn run(self: *MockServer) void {
        while (true) {
            var stream = self.server.accept(self.io) catch return;
            defer stream.close(self.io);
            self.handle(&stream) catch continue;
        }
    }

    fn handle(self: *MockServer, stream: *std.Io.net.Stream) !void {
        var head_buf: [8192]u8 = undefined;
        var len: usize = 0;
        while (len < head_buf.len) {
            var iov = [_][]u8{head_buf[len..]};
            const n = try stream.read(self.io, &iov);
            if (n == 0) return;
            len += n;
            if (std.mem.indexOf(u8, head_buf[0..len], "\r\n\r\n") != null) break;
        }

        const request = head_buf[0..len];
        if (std.mem.indexOf(u8, request, "Bearer test-token") != null) {
            self.saw_auth.store(true, .release);
        }

        const line_end = std.mem.indexOf(u8, request, "\r\n") orelse return;
        const line = request[0..line_end];
        const first_space = std.mem.indexOfScalar(u8, line, ' ') orelse return;
        const rest = line[first_space + 1 ..];
        const path_end = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
        const path = rest[0..path_end];

        _ = self.requests.fetchAdd(1, .monotonic);

        var status: []const u8 = "200 OK";
        var body: []const u8 = "{\"message\":\"not found\"}";
        if (std.mem.startsWith(u8, path, "/search/repositories")) {
            body = self.responses.search;
        } else if (std.mem.eql(u8, path, "/repos/demo/branches")) {
            body = self.responses.branches;
        } else if (std.mem.eql(u8, path, "/commits/1")) {
            body = self.responses.commit;
        } else if (std.mem.startsWith(u8, path, "/trees/tree123")) {
            _ = self.tree_requests.fetchAdd(1, .monotonic);
            body = self.responses.tree;
        } else if (std.mem.eql(u8, path, "/blobs/1")) {
            _ = self.blob_requests.fetchAdd(1, .monotonic);
            const remaining = self.blob_failures_remaining.load(.acquire);
            if (remaining > 0) {
                self.blob_failures_remaining.store(remaining - 1, .release);
                status = "500 Internal Server Error";
                body = "{}";
            } else {
                body = self.responses.blob;
            }
        } else {
            status = "404 Not Found";
        }

        var write_buffer: [4096]u8 = undefined;
        var writer = stream.writer(self.io, &write_buffer);
        var header_buf: [512]u8 = undefined;
        const header = try std.fmt.bufPrint(
            &header_buf,
            "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ status, body.len },
        );
        try writer.interface.writeAll(header);
        try writer.interface.writeAll(body);
        try writer.interface.flush();
    }
};

const MockResponses = struct {
    search: []const u8,
    branches: []const u8,
    commit: []const u8,
    tree: []const u8,
    blob: []const u8,
};

test "scrape mock repository, resume, and skip completed trees" {
    const previous_log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = previous_log_level;

    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var address = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var server = try address.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    const port = server.socket.address.getPort();
    const base = try std.fmt.allocPrint(arena, "http://127.0.0.1:{d}", .{port});

    const blob_text = "package main\n";
    const encoded_len = std.base64.standard.Encoder.calcSize(blob_text.len);
    const encoded = try allocator.alloc(u8, encoded_len);
    defer allocator.free(encoded);
    _ = std.base64.standard.Encoder.encode(encoded, blob_text);

    const responses: MockResponses = .{
        .search = try std.fmt.allocPrint(
            arena,
            "{{\"total_count\":1,\"incomplete_results\":false,\"items\":[{{\"id\":1,\"name\":\"demo\",\"branches_url\":\"{s}/repos/demo/branches{{/owner}}/{{repo}}\"}}]}}",
            .{base},
        ),
        .branches = try std.fmt.allocPrint(
            arena,
            "[{{\"name\":\"main\",\"commit\":{{\"sha\":\"commit-1\",\"url\":\"{s}/commits/1\"}}}}]",
            .{base},
        ),
        .commit = try std.fmt.allocPrint(
            arena,
            "{{\"commit\":{{\"tree\":{{\"sha\":\"tree123\",\"url\":\"{s}/trees/tree123\"}}}}}}",
            .{base},
        ),
        .tree = try std.fmt.allocPrint(
            arena,
            "{{\"sha\":\"tree123\",\"truncated\":false,\"tree\":[" ++
                "{{\"path\":\"src/main.go\",\"type\":\"blob\",\"size\":{d},\"url\":\"{s}/blobs/1\"}}," ++
                "{{\"path\":\"README.md\",\"type\":\"blob\",\"size\":3,\"url\":\"{s}/blobs/2\"}}," ++
                "{{\"path\":\"vendor\",\"type\":\"tree\"}}," ++
                "{{\"path\":\"submodule\",\"type\":\"commit\"}}" ++
                "]}}",
            .{ blob_text.len, base, base },
        ),
        .blob = try std.fmt.allocPrint(
            arena,
            "{{\"sha\":\"blob-1\",\"size\":{d},\"content\":\"{s}\",\"encoding\":\"base64\"}}",
            .{ blob_text.len, encoded },
        ),
    };

    var mock: MockServer = .{
        .server = server,
        .io = io,
        .responses = responses,
    };

    var server_group: Io.Group = .init;
    defer server_group.cancel(io);
    server_group.concurrent(io, MockServer.run, .{&mock}) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(dir_path);
    const out_dir = try std.fs.path.join(allocator, &.{ dir_path, "out" });
    defer allocator.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const state_path = try std.fs.path.join(allocator, &.{ out_dir, "state.json" });
    defer allocator.free(state_path);

    var state = try state_mod.State.load(allocator, io, state_path);
    defer state.deinit();
    try state.configure(out_dir, null);
    try state.save(io, state_path);

    var cancel: Cancel = .{};
    var client = try client_mod.Client.init(allocator, io, "test-token", &cancel, .{
        .max_retries = 1,
        .base_backoff_ms = 1,
    });
    defer client.deinit();

    const config: Config = .{
        .out_dir = out_dir,
        .language = "go",
        .workers = 2,
        .max_pages = 1,
        .api_base = base,
    };

    const file_path = try std.fs.path.join(allocator, &.{ out_dir, "demo", "tree123", "src", "main.go" });
    defer allocator.free(file_path);

    // A failed blob download must not record the tree as complete.
    mock.blob_failures_remaining.store(2, .release);
    var failed_runner = Runner.init(allocator, io, &state, state_path, &client, &cancel, config);
    try failed_runner.run();

    var incomplete = try state_mod.State.load(allocator, io, state_path);
    defer incomplete.deinit();
    try std.testing.expect(!incomplete.isComplete(1, "tree123"));
    try std.testing.expectError(
        error.FileNotFound,
        std.Io.Dir.cwd().access(io, file_path, .{}),
    );

    // The next run retries the incomplete tree and succeeds.
    mock.blob_failures_remaining.store(0, .release);
    var runner = Runner.init(allocator, io, &state, state_path, &client, &cancel, config);
    try runner.run();

    const content = try std.Io.Dir.cwd().readFileAlloc(io, file_path, allocator, .limited(1024));
    defer allocator.free(content);
    try std.testing.expectEqualStrings(blob_text, content);

    const ignored_path = try std.fs.path.join(allocator, &.{ out_dir, "demo", "tree123", "README.md" });
    defer allocator.free(ignored_path);
    try std.testing.expectError(
        error.FileNotFound,
        std.Io.Dir.cwd().access(io, ignored_path, .{}),
    );

    var reloaded = try state_mod.State.load(allocator, io, state_path);
    defer reloaded.deinit();
    try std.testing.expect(reloaded.isComplete(1, "tree123"));

    // Another run still inspects branches and the commit, but must not fetch
    // the already completed tree or its blobs again.
    var second_runner = Runner.init(allocator, io, &state, state_path, &client, &cancel, config);
    try second_runner.run();

    server_group.cancel(io);
    try std.testing.expectEqual(@as(usize, 14), mock.requests.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), mock.tree_requests.load(.acquire));
    try std.testing.expectEqual(@as(usize, 3), mock.blob_requests.load(.acquire));
    try std.testing.expect(mock.saw_auth.load(.acquire));

    const saved = try std.Io.Dir.cwd().readFileAlloc(io, state_path, allocator, .limited(1024 * 1024));
    defer allocator.free(saved);
    try std.testing.expect(std.mem.indexOf(u8, saved, "api_key") == null);
    try std.testing.expect(std.mem.indexOf(u8, saved, "test-token") == null);
}
