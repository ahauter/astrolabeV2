const std = @import("std");
const node = @import("node.zig");

/// A byte range in the original source.
///
/// `start` is inclusive and `end` is exclusive. A span with `end <= start` has
/// no source text; `.zero` is the canonical "no span" value.
pub const Span = struct {
    start: u32,
    end: u32,

    pub const zero: Span = .{ .start = 0, .end = 0 };

    pub fn hasSource(self: Span) bool {
        return self.end > self.start;
    }

    pub fn text(self: Span, source: []const u8) ?[]const u8 {
        if (!self.hasSource()) return null;
        if (self.end > source.len) return null;
        return source[self.start..self.end];
    }
};

/// A parallel tape of spans indexed by `node.Id`.
///
/// The node tape and span tape must stay in lockstep: `spans.len` is always
/// equal to the owning `Bonsai.nodeCount()` when the tape is enabled.
///
/// `source` is borrowed. It must outlive any call to `text`.
pub const SpanTape = struct {
    spans: std.MultiArrayList(Span) = .empty,
    source: []const u8,

    pub fn init(source: []const u8) SpanTape {
        return .{
            .source = source,
        };
    }

    pub fn deinit(self: *SpanTape, allocator: std.mem.Allocator) void {
        self.spans.deinit(allocator);
        self.* = undefined;
    }

    pub fn len(self: *const SpanTape) usize {
        return self.spans.len;
    }

    pub fn ensureUnusedCapacity(self: *SpanTape, allocator: std.mem.Allocator, count: usize) !void {
        try self.spans.ensureUnusedCapacity(allocator, count);
    }

    pub fn appendAssumeCapacity(self: *SpanTape, span: Span) void {
        self.spans.appendAssumeCapacity(span);
    }

    pub fn append(self: *SpanTape, allocator: std.mem.Allocator, span: Span) !void {
        try self.spans.append(allocator, span);
    }

    pub fn get(self: *const SpanTape, id: node.Id) Span {
        if (id >= self.spans.len) return .zero;
        return self.spans.get(id);
    }

    pub fn text(self: *const SpanTape, id: node.Id) ?[]const u8 {
        return self.get(id).text(self.source);
    }
};

/// A 1-based source position. Columns count UTF-8 bytes within the line so
/// they line up with diagnostics emitted by Go tooling.
pub const Position = struct {
    line: u32,
    column: u32,
};

pub const Range = struct {
    start: Position,
    end: Position,
};

/// Maps byte offsets to 1-based line/column positions.
pub const LineIndex = struct {
    source_len: u32,
    line_starts: []u32,

    pub fn init(allocator: std.mem.Allocator, source: []const u8) !LineIndex {
        var starts = std.ArrayList(u32).empty;
        errdefer starts.deinit(allocator);

        try starts.append(allocator, 0);
        for (source, 0..) |byte, index| {
            if (byte == '\n') {
                const next = std.math.cast(u32, index + 1) orelse
                    return error.SourceTooLarge;
                try starts.append(allocator, next);
            }
        }

        return .{
            .source_len = std.math.cast(u32, source.len) orelse
                return error.SourceTooLarge,
            .line_starts = try starts.toOwnedSlice(allocator),
        };
    }

    pub fn deinit(self: *LineIndex, allocator: std.mem.Allocator) void {
        allocator.free(self.line_starts);
        self.* = undefined;
    }

    pub fn position(self: *const LineIndex, offset: u32) Position {
        const clamped = @min(offset, self.source_len);
        const line_index = self.lineForOffset(clamped);
        const start = self.line_starts[line_index];
        return .{
            .line = line_index + 1,
            .column = clamped - start + 1,
        };
    }

    pub fn locate(self: *const LineIndex, span: Span) Range {
        return .{
            .start = self.position(span.start),
            .end = self.position(span.end),
        };
    }

    fn lineForOffset(self: *const LineIndex, offset: u32) u32 {
        // Greatest index whose line start is <= offset.
        var low: usize = 0;
        var high: usize = self.line_starts.len;
        while (low + 1 < high) {
            const mid = low + (high - low) / 2;
            if (self.line_starts[mid] <= offset) {
                low = mid;
            } else {
                high = mid;
            }
        }
        return @intCast(low);
    }
};

test "span tape stores spans by node id" {
    const source = "alpha beta gamma";
    var tape = SpanTape.init(source);
    defer tape.deinit(std.testing.allocator);

    try tape.append(std.testing.allocator, .{ .start = 0, .end = 5 });
    try tape.append(std.testing.allocator, .{ .start = 6, .end = 10 });
    try tape.append(std.testing.allocator, .zero);

    try std.testing.expectEqual(@as(usize, 3), tape.len());
    try std.testing.expectEqualStrings("alpha", tape.text(0).?);
    try std.testing.expectEqualStrings("beta", tape.text(1).?);
    try std.testing.expect(tape.text(2) == null);
    try std.testing.expect(tape.get(99).hasSource() == false);
}

test "line index reports 1-based byte columns" {
    const source = "a\nbb\nccc";
    var index = try LineIndex.init(std.testing.allocator, source);
    defer index.deinit(std.testing.allocator);

    try std.testing.expectEqual(Position{ .line = 1, .column = 1 }, index.position(0));
    try std.testing.expectEqual(Position{ .line = 1, .column = 2 }, index.position(1));
    try std.testing.expectEqual(Position{ .line = 2, .column = 1 }, index.position(2));
    try std.testing.expectEqual(Position{ .line = 2, .column = 3 }, index.position(4));
    try std.testing.expectEqual(Position{ .line = 3, .column = 1 }, index.position(5));
    try std.testing.expectEqual(Position{ .line = 3, .column = 4 }, index.position(8));
    try std.testing.expectEqual(Position{ .line = 3, .column = 4 }, index.position(99));
}

test "line index handles crlf and empty source" {
    var crlf = try LineIndex.init(std.testing.allocator, "a\r\nb");
    defer crlf.deinit(std.testing.allocator);
    try std.testing.expectEqual(Position{ .line = 2, .column = 1 }, crlf.position(3));

    var empty = try LineIndex.init(std.testing.allocator, "");
    defer empty.deinit(std.testing.allocator);
    try std.testing.expectEqual(Position{ .line = 1, .column = 1 }, empty.position(0));
}

test "line index locate spans across lines" {
    const source = "one\ntwo\nthree";
    var index = try LineIndex.init(std.testing.allocator, source);
    defer index.deinit(std.testing.allocator);

    const range = index.locate(.{ .start = 2, .end = 8 });
    try std.testing.expectEqual(Position{ .line = 1, .column = 3 }, range.start);
    try std.testing.expectEqual(Position{ .line = 3, .column = 1 }, range.end);
}
