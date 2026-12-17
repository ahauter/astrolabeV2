//! Exercise Zig-specific tree-sitter nodes for the astrolabe analyzer.
const std = @import("std");

// ---------- top-level declarations ----------

const MAX_DEPTH: u32 = 1 << 8;
var global_tick: u64 = 0;

const Config = struct {
    verbose: bool = false,
    retries: u8 = 3,
    name: []const u8 = "default",
    limit: ?u32 = null,
};

const BitFlags = packed struct {
    low: u1 = 0,
    high: u1 = 1,
};

// ---------- the shared function set ----------

pub fn fib(n: u32) u32 {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}

pub fn maxOf(a: i32, b: i32) i32 {
    return if (a > b) a else b; // if as expression
}

pub fn sumTo(n: u32) u32 {
    var total: u32 = 0;
    var i: u32 = 1;
    while (i <= n) : (i += 1) { // while with continue expression
        total += i;
    }
    return total;
}

pub fn isEven(n: i32) bool {
    return n % 2 == 0;
}

pub fn greet(allocator: std.mem.Allocator, name: []const u8) ![]u8 {
    return try std.fmt.allocPrint(allocator, "hello, {s}!", .{name}); // try, error union
}

pub fn countVowels(s: []const u8) usize {
    var count: usize = 0;
    for (s) |c| { // for-in capture
        switch (c) {
            'a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U' => count += 1,
            else => {},
        }
    }
    return count;
}

pub fn factorial(n: u64) u64 {
    if (n == 0) return 1;
    return n * factorial(n - 1);
}

pub fn dotProduct(xs: []const f64, ys: []const f64) f64 {
    var sum: f64 = 0;
    for (xs, ys, 0..) |x, y, i| { // multi capture with index
        _ = i;
        sum += x * y;
    }
    return sum;
}

// ---------- anytype / comptime parameters ----------

pub fn typedMax(comptime T: type, a: T, b: T) T {
    return if (a > b) a else b;
}

pub fn anytypeMax(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return if (a > b) a else b;
}

// ---------- optionals: orelse, .?, null ----------

pub fn findFirst(items: []const i32, wanted: i32) ?usize {
    for (items, 0..) |item, index| {
        if (item == wanted) return index;
    }
    return null;
}

pub fn optionalDemo(maybe: ?u8) u8 {
    const unwrapped = maybe orelse return 0; // orelse
    const viaQuestion = maybe.?; // unwrap expression
    _ = viaQuestion;
    const mapped = if (maybe) |m| m * 2 else 0; // optional capture in if
    return unwrapped + mapped;
}

// ---------- error unions: try, catch, errdefer ----------

pub const ParseError = error{ Empty, BadInt, Overflow, UnknownChar };

pub fn parseInt(s: []const u8) ParseError!u32 {
    if (s.len == 0) return error.Empty;
    var value: u32 = 0;
    for (s) |c| {
        const digit = c - '0';
        if (digit > 9) return error.UnknownChar;
        value = std.math.mul(u32, value, 10) catch return error.Overflow; // catch
        value += digit;
    }
    return value;
}

pub fn parseIntOrDefault(s: []const u8, fallback: u32) u32 {
    return parseInt(s) catch fallback;
}

pub fn parseIntOrMap(s: []const u8) u32 {
    return parseInt(s) catch |err| switch (err) { // catch capture + error switch
        error.Empty, error.BadInt => 0,
        error.Overflow, error.UnknownChar => 1,
    };
}

pub fn ifCatchElsePayload(s: []const u8) u32 {
    if (parseInt(s)) |value| {
        return value;
    } else |err| {
        _ = err;
        return 42;
    }
}

pub fn resourceDemo(allocator: std.mem.Allocator) !void {
    const buf = try allocator.alloc(u8, 16);
    errdefer allocator.free(buf); // errdefer
    defer allocator.free(buf); // defer
    buf[0] = 'x';
    const slice = buf[0..1]; // slice expression
    _ = slice;
}

// ---------- tagged unions and exhaustive switch ----------

pub const Shape = union(enum) {
    circle: f64,
    rect: struct { width: f64, height: f64 },
    polygon: []const [2]f64,
    empty: void,

    pub fn area(self: Shape) f64 {
        return switch (self) {
            .circle => |r| std.math.pi * r * r, // payload capture
            .rect => |rc| rc.width * rc.height,
            .polygon => |pts| blk: { // block expression
                var sum: f64 = 0;
                for (pts) |p| sum += p[0] * p[1];
                break :blk sum;
            },
            .empty => 0,
        };
    }
};

pub fn classify(n: i32) []const u8 {
    return switch (n) {
        0 => "zero",
        1, 2, 3 => "small",
        4...9 => |captured| blk: { // range with capture
            _ = captured;
            break :blk "medium";
        },
        10...99 => "two-digit",
        else => unreachable, // unreachable
    };
}

// ---------- labeled loops and blocks ----------

pub fn labeledSearch(grid: []const []const i32, wanted: i32) ?usize {
    outer: for (grid, 0..) |row, ri| {
        for (row, 0..) |cell, ci| {
            if (cell == wanted) return ri * row.len + ci;
            if (cell < 0) continue :outer; // labeled continue
        }
    }
    return null;
}

pub fn blockDemo(x: i32) i32 {
    const result = inner: {
        if (x > 100) break :inner -1;
        var acc: i32 = 0;
        while (acc < x) : (acc += 1) {
            if (acc == 50) {
                acc += 100;
                continue;
            }
        }
        break :inner acc;
    };
    return result;
}

// ---------- comptime ----------

pub const comptime_sum: u16 = blk: {
    var i: u8 = 0; // implicitly comptime inside a const initializer
    var total: u16 = 0;
    while (i < 10) : (i += 1) {
        total += i;
    }
    break :blk total;
};

pub inline fn inlineFor(xs: []const u8) usize {
    var sum: usize = 0;
    inline for (xs, 0..) |x, i| { // inline for
        sum += @as(usize, x) + i;
    }
    return sum;
}

comptime {
    _ = Shape; // top-level comptime block referencing decl
}

pub fn comptimeVarDemo() usize {
    var acc: usize = 0;
    comptime var j: usize = 0; // explicit comptime var
    inline while (j < 4) : (j += 1) { // inline while in runtime scope
        acc += j;
    }
    return acc;
}

// ---------- pointers, arrays, sentinels, many-item pointers ----------

pub fn pointerDemo() i32 {
    var value: i32 = 5;
    const ptr: *i32 = &value;
    ptr.* += 1; // deref assignment
    const const_ptr: *const i32 = &value;
    return const_ptr.* + ptr.*;
}

pub const message: []const u8 = "hello";
pub const c_string: *const [5:0]u8 = "hello"; // sentinel-terminated array pointer
pub const fixed: [4]i32 = .{ 1, 2, 3, 4 };
pub const inferred = [_]u8{ 'a', 'b' };
pub const undefined_arr: [3]bool = undefined;

pub fn manyPointerDemo() u8 {
    const data = "abc";
    const many: [*]const u8 = data.ptr; // many-item pointer
    const third_byte = many[2];
    const sliced = data[1..2];
    _ = sliced;
    return third_byte;
}

// ---------- operators, builtins, multiline string, void, discard ----------

pub const banner =
    \\multiline line one
    \\multiline line two
;

pub fn operatorDemo(a: u8, b: u8) u8 {
    const shifted = (a << 2) | (b >> 1);
    const masked = shifted & 0b1111;
    const flipped = masked ^ 0xFF;
    const wrapped = flipped +% 1; // wrapping arithmetic
    const clamped = @min(wrapped, @as(u8, 200));
    const widened = @as(u16, clamped);
    _ = global_tick;
    global_tick += 1;
    return @truncate(widened);
}

pub fn enumDemo() []const u8 {
    const Level = enum(u2) { debug = 0, info, warn, err };
    const level: Level = .info;
    const as_int = @intFromEnum(level);
    _ = as_int;
    const back = @as(Level, @enumFromInt(2));
    return switch (back) {
        .debug, .info => "chatty",
        .warn, .err => "quiet",
    };
}

// ---------- defer ordering and inline calls ----------

pub fn deferOrder() []const u8 {
    var buffer = std.ArrayList(u8).init(std.testing.allocator);
    defer buffer.deinit();
    defer buffer.append('z') catch {}; // defer with an expression
    errdefer buffer.clearRetainingCapacity();
    buffer.append('a') catch {};
    return banner;
}

extern fn externalLike(x: i32) callconv(.c) i32;

pub fn callConvDemo() i32 {
    const f: fn (i32) callconv(.c) i32 = externalLike; // callconv in fn type
    const result = f(1);
    _ = result;
    return @call(.always_inline, maxOf, .{ 3, 4 }); // @call with modifier
}

// ---------- test block ----------

test "fib sequence" {
    try std.testing.expectEqual(@as(u32, 5), fib(5));
    try std.testing.expect(!isEven(3));
}

test "error union" {
    const good = parseInt("123") catch 0;
    try std.testing.expectEqual(@as(u32, 123), good);
}
