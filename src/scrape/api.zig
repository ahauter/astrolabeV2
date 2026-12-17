const std = @import("std");

const Allocator = std.mem.Allocator;

pub const RepoSearchResponse = struct {
    total_count: i64 = 0,
    incomplete_results: bool = false,
    items: []RepoItem = &.{},
};

pub const RepoItem = struct {
    id: i64,
    name: []const u8,
    branches_url: []const u8,
};

pub const BranchInfo = struct {
    name: []const u8 = "",
    commit: CommitInfo = .{},
};

pub const CommitInfo = struct {
    sha: []const u8 = "",
    url: []const u8 = "",
};

pub const CommitResponse = struct {
    commit: CommitDetail,
};

pub const CommitDetail = struct {
    tree: TreeInfo,
};

pub const TreeInfo = struct {
    sha: []const u8,
    url: []const u8,
};

pub const TreeResponse = struct {
    sha: []const u8 = "",
    tree: []TreeEntry = &.{},
    truncated: bool = false,
};

pub const TreeEntry = struct {
    path: []const u8,
    mode: []const u8 = "",
    type: []const u8 = "",
    sha: []const u8 = "",
    size: ?i64 = null,
    url: []const u8 = "",
};

pub const BlobResponse = struct {
    sha: []const u8 = "",
    size: i64 = -1,
    content: []const u8 = "",
    encoding: []const u8 = "",
};

pub fn parseJson(comptime T: type, allocator: Allocator, bytes: []const u8) !T {
    return std.json.parseFromSliceLeaky(T, allocator, bytes, .{
        .ignore_unknown_fields = true,
        .allocate = .alloc_always,
    });
}

/// Decode GitHub's standard base64 blob payload. GitHub may wrap encoded
/// content with line breaks, so ASCII whitespace is ignored.
pub fn decodeBlobContent(allocator: Allocator, content: []const u8) ![]u8 {
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);
    try clean.ensureTotalCapacity(allocator, content.len);
    for (content) |byte| {
        switch (byte) {
            ' ', '\t', '\r', '\n' => {},
            else => clean.appendAssumeCapacity(byte),
        }
    }

    const decoded_len = try std.base64.standard.Decoder.calcSizeForSlice(clean.items);
    const decoded = try allocator.alloc(u8, decoded_len);
    errdefer allocator.free(decoded);
    try std.base64.standard.Decoder.decode(decoded, clean.items);
    return decoded;
}

/// Extract the `rel="next"` URL from a GitHub Link header.
pub fn parseNextLink(allocator: Allocator, link: []const u8) !?[]u8 {
    var segments = std.mem.splitScalar(u8, link, ',');
    while (segments.next()) |segment_raw| {
        const segment = std.mem.trim(u8, segment_raw, " \t");
        if (segment.len == 0 or segment[0] != '<') continue;
        const close = std.mem.indexOfScalar(u8, segment, '>') orelse continue;
        if (close <= 1) continue;
        const params = segment[close + 1 ..];
        const is_next = std.mem.indexOf(u8, params, "rel=\"next\"") != null or
            std.mem.indexOf(u8, params, "rel=next") != null;
        if (is_next) return try allocator.dupe(u8, segment[1..close]);
    }
    return null;
}

/// GitHub repository search URLs often contain URI template suffixes such as
/// `{/owner}/{repo}`. The scraper only needs the concrete URL prefix.
pub fn stripUrlTemplate(url: []const u8) []const u8 {
    const brace = std.mem.indexOfScalar(u8, url, '{') orelse return url;
    return url[0..brace];
}

pub fn withRecursiveQuery(allocator: Allocator, tree_url: []const u8) ![]u8 {
    if (std.mem.indexOfScalar(u8, tree_url, '?') != null) {
        return std.fmt.allocPrint(allocator, "{s}&recursive=1", .{tree_url});
    }
    return std.fmt.allocPrint(allocator, "{s}?recursive=1", .{tree_url});
}

fn encodeQueryComponent(writer: *std.Io.Writer, value: []const u8) !void {
    const hex = "0123456789ABCDEF";
    for (value) |byte| {
        const unreserved = (byte >= 'a' and byte <= 'z') or
            (byte >= 'A' and byte <= 'Z') or
            (byte >= '0' and byte <= '9') or
            byte == '-' or byte == '.' or byte == '_' or byte == '~';
        if (unreserved) {
            try writer.writeByte(byte);
        } else {
            try writer.writeAll(&.{ '%', hex[byte >> 4], hex[byte & 0x0f] });
        }
    }
}

pub fn buildSearchUrl(
    allocator: Allocator,
    api_base: []const u8,
    license: []const u8,
    language: []const u8,
    page: usize,
) ![]u8 {
    const query = try std.fmt.allocPrint(allocator, "license:{s} language:{s}", .{ license, language });
    defer allocator.free(query);

    var encoded: std.Io.Writer.Allocating = .init(allocator);
    defer encoded.deinit();
    try encodeQueryComponent(&encoded.writer, query);

    const base = std.mem.trimEnd(u8, api_base, "/");
    return std.fmt.allocPrint(
        allocator,
        "{s}/search/repositories?q={s}&per_page=100&page={d}",
        .{ base, encoded.written(), page },
    );
}

test "parse search and tree responses with unknown fields" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const search_body =
        \\{
        \\  "total_count": 42,
        \\  "incomplete_results": false,
        \\  "items": [
        \\    {
        \\      "id": 123,
        \\      "name": "sample",
        \\      "branches_url": "https://api.github.com/repos/a/sample/branches{/owner}/{repo}",
        \\      "extra": {"ignored": true}
        \\    }
        \\  ]
        \\}
    ;
    const search = try parseJson(RepoSearchResponse, arena, search_body);
    try std.testing.expectEqual(@as(i64, 42), search.total_count);
    try std.testing.expectEqual(@as(usize, 1), search.items.len);
    try std.testing.expectEqualStrings("sample", search.items[0].name);
    try std.testing.expectEqualStrings(
        "https://api.github.com/repos/a/sample/branches",
        stripUrlTemplate(search.items[0].branches_url),
    );

    const tree_body =
        \\{
        \\  "sha": "tree-sha",
        \\  "truncated": false,
        \\  "tree": [
        \\    {"path": "src/main.go", "type": "blob", "size": 10, "url": "https://example/blob"},
        \\    {"path": "vendor", "type": "tree"},
        \\    {"path": "submodule", "type": "commit"}
        \\  ]
        \\}
    ;
    const tree = try parseJson(TreeResponse, arena, tree_body);
    try std.testing.expect(!tree.truncated);
    try std.testing.expectEqual(@as(usize, 3), tree.tree.len);
    try std.testing.expectEqualStrings("src/main.go", tree.tree[0].path);
    try std.testing.expectEqual(@as(?i64, 10), tree.tree[0].size);
    try std.testing.expectEqual(@as(?i64, null), tree.tree[1].size);
}

test "decode wrapped base64 blob content" {
    const decoded = try decodeBlobContent(std.testing.allocator, "aGVs\nbG8h\r\n");
    defer std.testing.allocator.free(decoded);
    try std.testing.expectEqualStrings("hello!", decoded);
}

test "parse next page link" {
    const link = "<https://api.github.com/search/repositories?q=x&page=2>; rel=\"next\", " ++
        "<https://api.github.com/search/repositories?q=x&page=10>; rel=\"last\"";
    const next = (try parseNextLink(std.testing.allocator, link)).?;
    defer std.testing.allocator.free(next);
    try std.testing.expectEqualStrings(
        "https://api.github.com/search/repositories?q=x&page=2",
        next,
    );

    const last = "<https://api.github.com/search/repositories?q=x&page=10>; rel=\"last\"";
    try std.testing.expect((try parseNextLink(std.testing.allocator, last)) == null);
}

test "build encoded search URL and add recursive tree query" {
    const url = try buildSearchUrl(
        std.testing.allocator,
        "https://api.github.com/",
        "mit",
        "c++",
        2,
    );
    defer std.testing.allocator.free(url);
    try std.testing.expectEqualStrings(
        "https://api.github.com/search/repositories?q=license%3Amit%20language%3Ac%2B%2B&per_page=100&page=2",
        url,
    );

    const tree_url = try withRecursiveQuery(std.testing.allocator, "https://api.github.com/tree/abc");
    defer std.testing.allocator.free(tree_url);
    try std.testing.expectEqualStrings("https://api.github.com/tree/abc?recursive=1", tree_url);
}
