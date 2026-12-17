const std = @import("std");
const api = @import("api.zig");
const Cancel = @import("cancel.zig").Cancel;

const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const Config = struct {
    max_retries: u32 = 5,
    base_backoff_ms: u64 = 1_000,
    max_backoff_ms: u64 = 60_000,
    max_body_bytes: usize = 256 * 1024 * 1024,
};

const RateGate = struct {
    mutex: Io.Mutex = .init,
    not_before_ns: i128 = 0,

    fn wait(self: *RateGate, io: Io, cancel: *const Cancel) !void {
        while (true) {
            try cancel.check();

            self.mutex.lockUncancelable(io);
            const until = self.not_before_ns;
            self.mutex.unlock(io);

            const now = nowAwakeNs(io);
            if (now >= until) return;

            const remaining_ms: i128 = @divFloor(until - now, std.time.ns_per_ms) + 1;
            const sleep_ms: i64 = @intCast(@min(remaining_ms, @as(i128, 500)));
            try std.Io.sleep(io, .fromMilliseconds(sleep_ms), .awake);
        }
    }

    fn deferFor(self: *RateGate, io: Io, delay_ms: u64) void {
        if (delay_ms == 0) return;
        const deadline = nowAwakeNs(io) + @as(i128, delay_ms) * std.time.ns_per_ms;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (deadline > self.not_before_ns) self.not_before_ns = deadline;
    }
};

fn nowAwakeNs(io: Io) i128 {
    return @as(i128, std.Io.Clock.awake.now(io).nanoseconds);
}

const HeaderMeta = struct {
    rate_reset_epoch: ?u64 = null,
    rate_remaining: ?u64 = null,
    retry_after_seconds: ?u64 = null,
    link: ?[]const u8 = null,
};

const RawResponse = struct {
    status: std.http.Status,
    body: []u8,
    next_url: ?[]u8,
    meta: HeaderMeta,

    fn deinit(self: *RawResponse, allocator: Allocator) void {
        allocator.free(self.body);
        if (self.next_url) |next| allocator.free(next);
        self.* = undefined;
    }
};

pub const Response = struct {
    status: std.http.Status,
    body: []u8,
    next_url: ?[]u8 = null,

    pub fn deinit(self: *Response, allocator: Allocator) void {
        allocator.free(self.body);
        if (self.next_url) |next| allocator.free(next);
        self.* = undefined;
    }
};

pub const Client = struct {
    allocator: Allocator,
    io: Io,
    http: std.http.Client,
    auth_header: []u8,
    cancel: *const Cancel,
    config: Config,
    gate: RateGate = .{},

    const user_agent = "astrolabev2-z-scraper/0.1";

    pub fn init(
        allocator: Allocator,
        io: Io,
        token: []const u8,
        cancel: *const Cancel,
        config: Config,
    ) !Client {
        const auth_header = try std.fmt.allocPrint(allocator, "Bearer {s}", .{token});
        errdefer allocator.free(auth_header);

        return .{
            .allocator = allocator,
            .io = io,
            .http = .{ .allocator = allocator, .io = io },
            .auth_header = auth_header,
            .cancel = cancel,
            .config = config,
        };
    }

    pub fn deinit(self: *Client) void {
        self.http.deinit();
        self.allocator.free(self.auth_header);
        self.* = undefined;
    }

    /// Perform a GET with retries and shared rate-limit coordination.
    /// The returned response body and next-page link are owned by `allocator`.
    pub fn get(self: *Client, allocator: Allocator, url: []const u8) !Response {
        var attempt: u32 = 0;
        while (attempt <= self.config.max_retries) : (attempt += 1) {
            try self.cancel.check();
            try self.gate.wait(self.io, self.cancel);
            try self.cancel.check();

            const raw_result = self.requestOnce(allocator, url);
            var raw = raw_result catch |err| {
                switch (err) {
                    error.OutOfMemory,
                    error.Canceled,
                    error.InvalidUrl,
                    error.ResponseTooLarge,
                    => return err,
                    else => {},
                }
                if (attempt >= self.config.max_retries) {
                    std.log.warn("request failed after retries: {s}: {s}", .{ url, @errorName(err) });
                    return err;
                }
                const delay = self.backoffDelay(attempt);
                std.log.warn("request failed ({s}); retrying in {d}ms", .{ @errorName(err), delay });
                self.gate.deferFor(self.io, delay);
                continue;
            };

            if (raw.status == .ok) {
                return .{
                    .status = raw.status,
                    .body = raw.body,
                    .next_url = raw.next_url,
                };
            }

            const retry_kind = classifyStatus(raw.status, raw.meta);
            if (retry_kind != .permanent) {
                if (attempt >= self.config.max_retries) {
                    std.log.warn(
                        "request failed after retries with HTTP {d}: {s}",
                        .{ @backingInt(raw.status), url },
                    );
                    raw.deinit(allocator);
                    return error.RetryExhausted;
                }

                const delay = switch (retry_kind) {
                    .rate_limited => self.rateDelay(raw.meta, attempt),
                    .transient => self.backoffDelay(attempt),
                    .permanent => unreachable,
                };
                std.log.warn(
                    "HTTP {d} for {s}; retrying in {d}ms",
                    .{ @backingInt(raw.status), url, delay },
                );
                self.gate.deferFor(self.io, delay);
                raw.deinit(allocator);
                continue;
            }

            std.log.warn(
                "GitHub request failed with HTTP {d}: {s}",
                .{ @backingInt(raw.status), url },
            );
            raw.deinit(allocator);
            return error.HttpStatusError;
        }
        return error.RetryExhausted;
    }

    fn requestOnce(self: *Client, allocator: Allocator, url: []const u8) !RawResponse {
        const uri = std.Uri.parse(url) catch return error.InvalidUrl;

        var req = try self.http.request(.GET, uri, .{
            .headers = .{
                .user_agent = .{ .override = user_agent },
                .authorization = .{ .override = self.auth_header },
                .accept_encoding = .omit,
            },
        });
        defer req.deinit();

        try req.sendBodiless();

        var redirect_buffer: [8192]u8 = undefined;
        var response = try req.receiveHead(&redirect_buffer);

        if (response.head.content_length) |length| {
            if (length > self.config.max_body_bytes) return error.ResponseTooLarge;
        }

        var meta: HeaderMeta = .{};
        var headers = response.head.iterateHeaders();
        while (headers.next()) |header| {
            captureHeader(&meta, header.name, header.value);
        }

        var transfer_buffer: [64]u8 = undefined;
        const reader = response.reader(&transfer_buffer);
        var body_writer: std.Io.Writer.Allocating = .init(allocator);
        errdefer body_writer.deinit();

        _ = reader.streamRemaining(&body_writer.writer) catch return error.HttpReadFailed;
        if (body_writer.written().len > self.config.max_body_bytes) {
            return error.ResponseTooLarge;
        }
        const body = try body_writer.toOwnedSlice();
        errdefer allocator.free(body);

        var next_url: ?[]u8 = null;
        if (meta.link) |link| {
            next_url = try api.parseNextLink(allocator, link);
        }

        return .{
            .status = response.head.status,
            .body = body,
            .next_url = next_url,
            .meta = meta,
        };
    }

    fn backoffDelay(self: *Client, attempt: u32) u64 {
        const shift: u6 = @intCast(@min(attempt, 20));
        var delay = self.config.base_backoff_ms * (@as(u64, 1) << shift);
        delay = @min(delay, self.config.max_backoff_ms);

        var jitter_bytes: [8]u8 = undefined;
        self.io.random(&jitter_bytes);
        const jitter_bound = @max(@as(u64, 1), delay / 4);
        const jitter = std.mem.readInt(u64, &jitter_bytes, .little) % jitter_bound;
        return delay + jitter;
    }

    fn rateDelay(self: *Client, meta: HeaderMeta, attempt: u32) u64 {
        if (meta.retry_after_seconds) |seconds| {
            return @max(@as(u64, 1), seconds) * 1000;
        }
        if (meta.rate_reset_epoch) |reset_epoch| {
            const now_seconds: i64 = @intCast(@divFloor(
                std.Io.Clock.real.now(self.io).nanoseconds,
                std.time.ns_per_s,
            ));
            const reset_i64: i64 = @intCast(reset_epoch);
            const delta = reset_i64 - now_seconds;
            if (delta > 0) return @as(u64, @intCast(delta)) * 1000 + 1000;
            return 1000;
        }
        return self.backoffDelay(attempt);
    }
};

const RetryKind = enum {
    permanent,
    transient,
    rate_limited,
};

fn classifyStatus(status: std.http.Status, meta: HeaderMeta) RetryKind {
    if (status == .too_many_requests) return .rate_limited;
    if (status == .forbidden) {
        const rate_limited = meta.retry_after_seconds != null or meta.rate_remaining == 0;
        return if (rate_limited) .rate_limited else .permanent;
    }
    if (status.class() == .server_error) return .transient;
    return .permanent;
}

fn captureHeader(meta: *HeaderMeta, name: []const u8, value: []const u8) void {
    if (std.ascii.eqlIgnoreCase(name, "x-ratelimit-reset")) {
        meta.rate_reset_epoch = std.fmt.parseInt(u64, value, 10) catch null;
    } else if (std.ascii.eqlIgnoreCase(name, "x-ratelimit-remaining")) {
        meta.rate_remaining = std.fmt.parseInt(u64, value, 10) catch null;
    } else if (std.ascii.eqlIgnoreCase(name, "retry-after")) {
        meta.retry_after_seconds = std.fmt.parseInt(u64, value, 10) catch null;
    } else if (std.ascii.eqlIgnoreCase(name, "link")) {
        meta.link = value;
    }
}

test "classify retryable HTTP statuses" {
    try std.testing.expectEqual(RetryKind.rate_limited, classifyStatus(.too_many_requests, .{}));
    try std.testing.expectEqual(
        RetryKind.rate_limited,
        classifyStatus(.forbidden, .{ .rate_remaining = 0 }),
    );
    try std.testing.expectEqual(RetryKind.permanent, classifyStatus(.forbidden, .{}));
    try std.testing.expectEqual(RetryKind.permanent, classifyStatus(.not_found, .{}));
    try std.testing.expectEqual(RetryKind.transient, classifyStatus(.bad_gateway, .{}));
}

test "capture rate limit headers" {
    var meta: HeaderMeta = .{};
    captureHeader(&meta, "X-RateLimit-Remaining", "0");
    captureHeader(&meta, "x-ratelimit-reset", "1700000000");
    captureHeader(&meta, "Retry-After", "30");
    captureHeader(&meta, "Link", "<https://example/next>; rel=\"next\"");

    try std.testing.expectEqual(@as(?u64, 0), meta.rate_remaining);
    try std.testing.expectEqual(@as(?u64, 1700000000), meta.rate_reset_epoch);
    try std.testing.expectEqual(@as(?u64, 30), meta.retry_after_seconds);
    try std.testing.expectEqualStrings("<https://example/next>; rel=\"next\"", meta.link.?);
}

test "rate gate respects cancellation while waiting" {
    var gate: RateGate = .{};
    const io = std.testing.io;
    gate.deferFor(io, 25);

    var cancel: Cancel = .{};
    cancel.set();
    try std.testing.expectError(error.Canceled, gate.wait(io, &cancel));

    var active: Cancel = .{};
    try gate.wait(io, &active);
}
