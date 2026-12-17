const std = @import("std");
const node = @import("ast/node.zig");
const bonsai = @import("ast/bonsai.zig");
const cfg_mod = @import("cfg/root.zig");
const cfg_ast = @import("cfg/ast.zig");
const cfg_build = @import("cfg/build.zig");
const cfg_walk = @import("cfg/walk.zig");
const dfg_mod = @import("dfg/root.zig");
const dfg_node = @import("dfg/node.zig");
const dfg_build = @import("dfg/build.zig");
const dfg_walk = @import("dfg/walk.zig");
const span_mod = @import("ast/span.zig");
const tree_sitter = @import("frontend/tree_sitter.zig");
const zig_frontend = @import("frontend/zig_frontend.zig");
const c_frontend = @import("frontend/c_frontend.zig");
const ts = @import("tree-sitter");
const grammar = @import("frontend/grammar.zig");

pub const Language = enum { go, zig, c };

pub const Check = enum {
    unreachable_code,
    unused_local,
    unused_parameter,
    unused_value,
};

pub const CheckSet = std.enums.EnumSet(Check);

pub fn defaultChecks(language: Language) CheckSet {
    return switch (language) {
        .go, .zig, .c => CheckSet.init(.{
            .unreachable_code = true,
            .unused_local = true,
        }),
    };
}

pub const Diagnostic = struct {
    check: Check,
    file: []const u8,
    span: span_mod.Span,
    range: span_mod.Range,
    node: node.Id,
    node_kind: node.Kind,
    symbol: ?[]const u8 = null,
    function: ?[]const u8 = null,
};

pub const Stats = struct {
    nodes: usize = 0,
    blocks: usize = 0,
    cfg_blocks: usize = 0,
    cfg_edges: usize = 0,
    cfg_functions: usize = 0,
    dfg_values: usize = 0,
    dfg_functions: usize = 0,
    dfg_operands: usize = 0,
    dfg_operand_sizes: usize = 0,
    unknown_kinds: usize = 0,
};

pub const Timings = struct {
    parse_ns: u64 = 0,
    convert_ns: u64 = 0,
    cfg_ns: u64 = 0,
    dfg_ns: u64 = 0,
    checks_ns: u64 = 0,
    total_ns: u64 = 0,
};

pub const Options = struct {
    language: Language = .go,
    checks: ?CheckSet = null,
    include_extras: bool = false,
    track_spans: bool = true,
    io: ?std.Io = null,
    source_path: []const u8 = "<input>",
    max_source_bytes: usize = 64 * 1024 * 1024,
};

pub const Error = error{
    ParseFailed,
    SpansRequired,
    SourceTooLarge,
    UnsupportedLanguage,
};

pub const Result = struct {
    path: []u8,
    source: []const u8,
    options: Options,

    bonsai: bonsai.Bonsai,
    cfg: ?cfg_mod.Cfg = null,
    dfg: ?dfg_mod.Dfg = null,

    diagnostics: []Diagnostic,
    stats: Stats = .{},
    timings: Timings = .{},
    parse_error: bool = false,

    pub fn deinit(self: *Result, allocator: std.mem.Allocator) void {
        if (self.dfg) |*dfg| dfg.deinit(allocator);
        if (self.cfg) |*cfg| cfg.deinit(allocator);
        self.bonsai.deinit(allocator);
        allocator.free(self.diagnostics);
        allocator.free(self.path);
        allocator.destroy(self);
    }

    pub fn graph(self: *const Result) *const cfg_mod.Cfg {
        return &self.cfg.?;
    }

    pub fn dataflow(self: *const Result) *const dfg_mod.Dfg {
        return &self.dfg.?;
    }
};

pub const Analyzer = struct {
    options: Options,
    language: *const ts.Language,
    parser: *ts.Parser,

    pub fn init(options: Options) !Analyzer {
        const language = switch (options.language) {
            .go => grammar.tree_sitter_go(),
            .zig => grammar.tree_sitter_zig(),
            .c => grammar.tree_sitter_c(),
        };
        errdefer language.destroy();

        const parser = ts.Parser.create();
        errdefer parser.destroy();
        try parser.setLanguage(language);

        return .{
            .options = options,
            .language = language,
            .parser = parser,
        };
    }

    pub fn deinit(self: *Analyzer) void {
        self.parser.destroy();
        self.language.destroy();
        self.* = undefined;
    }

    pub fn analyze(self: *Analyzer, allocator: std.mem.Allocator, source: []const u8) !*Result {
        if (source.len > self.options.max_source_bytes) return error.SourceTooLarge;

        const checks = self.options.checks orelse defaultChecks(self.options.language);
        if (checks.count() > 0 and !self.options.track_spans) return error.SpansRequired;

        const io = self.options.io;
        const total_start = nowNs(io);

        const result = try allocator.create(Result);
        errdefer allocator.destroy(result);
        result.source = source;
        result.options = self.options;
        result.path = try allocator.dupe(u8, self.options.source_path);
        errdefer allocator.free(result.path);
        result.bonsai = bonsai.Bonsai.init();
        errdefer result.bonsai.deinit(allocator);
        result.cfg = null;
        result.dfg = null;
        result.diagnostics = try allocator.alloc(Diagnostic, 0);
        errdefer allocator.free(result.diagnostics);
        result.stats = .{};
        result.timings = .{};
        result.parse_error = false;

        const parse_start = nowNs(io);
        const tree = self.parser.parseString(source, null) orelse return error.ParseFailed;
        defer tree.destroy();
        result.parse_error = tree.rootNode().hasError();
        const parse_end = nowNs(io);

        const convert_start = nowNs(io);
        result.bonsai = switch (self.options.language) {
            .go => try tree_sitter.fromTree(allocator, tree, source, .{
                .include_extras = self.options.include_extras,
                .track_spans = self.options.track_spans,
            }),
            .zig => try zig_frontend.fromTree(allocator, tree, source, .{
                .include_extras = self.options.include_extras,
                .track_spans = self.options.track_spans,
            }),
            .c => try c_frontend.fromTree(allocator, tree, source, .{
                .include_extras = self.options.include_extras,
                .track_spans = self.options.track_spans,
            }),
        };
        const convert_end = nowNs(io);

        const cfg_start = nowNs(io);
        result.cfg = try cfg_build.build(allocator, &result.bonsai);
        errdefer if (result.cfg) |*cfg| cfg.deinit(allocator);
        const cfg_end = nowNs(io);

        const dfg_start = nowNs(io);
        result.dfg = try dfg_build.build(allocator, &result.bonsai, &result.cfg.?);
        errdefer if (result.dfg) |*dfg| dfg.deinit(allocator);
        const dfg_end = nowNs(io);

        var line_index = try span_mod.LineIndex.init(allocator, source);
        defer line_index.deinit(allocator);

        var diagnostics = std.ArrayList(Diagnostic).empty;
        errdefer diagnostics.deinit(allocator);

        const checks_start = nowNs(io);
        if (checks.contains(.unreachable_code)) {
            try appendUnreachable(allocator, result, &line_index, &diagnostics);
        }
        if (checks.contains(.unused_local) or
            checks.contains(.unused_parameter) or
            checks.contains(.unused_value))
        {
            try appendUnused(allocator, result, &line_index, checks, &diagnostics);
        }
        const checks_end = nowNs(io);

        std.mem.sort(Diagnostic, diagnostics.items, {}, diagnosticLessThan);
        const owned_diagnostics = try diagnostics.toOwnedSlice(allocator);
        allocator.free(result.diagnostics);
        result.diagnostics = owned_diagnostics;

        result.stats = computeStats(result);
        result.timings = .{
            .parse_ns = parse_end - parse_start,
            .convert_ns = convert_end - convert_start,
            .cfg_ns = cfg_end - cfg_start,
            .dfg_ns = dfg_end - dfg_start,
            .checks_ns = checks_end - checks_start,
            .total_ns = nowNs(io) - total_start,
        };

        return result;
    }
};

pub fn run(allocator: std.mem.Allocator, source: []const u8, options: Options) !*Result {
    var analyzer = try Analyzer.init(options);
    defer analyzer.deinit();
    return analyzer.analyze(allocator, source);
}

fn nowNs(io: ?std.Io) u64 {
    const actual_io = io orelse return 0;
    const nanoseconds = std.Io.Clock.awake.now(actual_io).nanoseconds;
    if (nanoseconds <= 0) return 0;
    return @intCast(nanoseconds);
}

fn diagnosticLessThan(_: void, a: Diagnostic, b: Diagnostic) bool {
    if (a.span.start != b.span.start) return a.span.start < b.span.start;
    return @backingInt(a.check) < @backingInt(b.check);
}

fn nameText(tree: *const bonsai.Bonsai, id: node.Id) ?[]const u8 {
    if (id == node.none) return null;
    return switch (tree.kindAt(id)) {
        .identifier, .typeIdentifier => tree.identifierValue(tree.dataAt(id)),
        else => null,
    };
}

fn functionNameForBlock(
    cfg: *const cfg_mod.Cfg,
    tree: *const bonsai.Bonsai,
    block: cfg_mod.Id,
) ?[]const u8 {
    for (cfg.functions.items) |function| {
        if (block >= function.block_start and block < function.block_end) {
            return nameText(tree, function.name);
        }
    }
    return null;
}

fn spanForNode(result: *const Result, id: node.Id) span_mod.Span {
    var found = result.bonsai.spanAt(id);
    if (found.hasSource()) return found;

    const origin = result.dfg.?.originAt(id);
    if (origin != dfg_node.none and origin < result.bonsai.nodeCount()) {
        found = result.bonsai.spanAt(@intCast(origin));
    }
    return found;
}

fn pushDiagnostic(
    allocator: std.mem.Allocator,
    diagnostics: *std.ArrayList(Diagnostic),
    line_index: *const span_mod.LineIndex,
    result: *const Result,
    check: Check,
    id: node.Id,
    span_value: span_mod.Span,
    symbol: ?[]const u8,
    function: ?[]const u8,
) !void {
    if (!span_value.hasSource()) return;
    const kind: node.Kind = if (id == node.none or id >= result.bonsai.nodeCount())
        .unknown
    else
        result.bonsai.kindAt(id);
    try diagnostics.append(allocator, .{
        .check = check,
        .file = result.path,
        .span = span_value,
        .range = line_index.locate(span_value),
        .node = id,
        .node_kind = kind,
        .symbol = symbol,
        .function = function,
    });
}

fn appendUnreachable(
    allocator: std.mem.Allocator,
    result: *Result,
    line_index: *const span_mod.LineIndex,
    diagnostics: *std.ArrayList(Diagnostic),
) !void {
    const cfg = &result.cfg.?;
    var report = try cfg_walk.checkUnreachable(allocator, cfg);
    defer report.deinit(allocator);

    for (report.locations) |location| {
        var span_value = result.bonsai.spanAt(location.node);
        if (!span_value.hasSource()) {
            const ref = cfg.blockRef(location.block);
            if (ref.node != node.none) span_value = result.bonsai.spanAt(ref.node);
        }
        try pushDiagnostic(
            allocator,
            diagnostics,
            line_index,
            result,
            .unreachable_code,
            location.node,
            span_value,
            null,
            functionNameForBlock(cfg, &result.bonsai, location.block),
        );
    }

    for (report.unreachable_blocks) |block_id| {
        const ref = cfg.blockRef(block_id);
        if (ref.node == node.none) continue;

        var target = ref.node;
        var span_value = result.bonsai.spanAt(target);

        const members = try cfg_ast.blockMembers(allocator, &result.bonsai, ref);
        defer allocator.free(members);
        for (members) |member| {
            const member_span = result.bonsai.spanAt(member);
            if (member_span.hasSource()) {
                target = member;
                span_value = member_span;
                break;
            }
        }

        try pushDiagnostic(
            allocator,
            diagnostics,
            line_index,
            result,
            .unreachable_code,
            target,
            span_value,
            null,
            functionNameForBlock(cfg, &result.bonsai, block_id),
        );
    }
}

fn appendUnused(
    allocator: std.mem.Allocator,
    result: *Result,
    line_index: *const span_mod.LineIndex,
    checks: CheckSet,
    diagnostics: *std.ArrayList(Diagnostic),
) !void {
    const dfg = &result.dfg.?;
    var index = try dfg_walk.Index.init(allocator, dfg);
    defer index.deinit(allocator);

    if (checks.contains(.unused_local) or checks.contains(.unused_parameter)) {
        var report = try dfg_walk.unusedVariables(allocator, &index);
        defer report.deinit(allocator);

        for (report.variables) |variable| {
            const check: Check = if (variable.kind == .parameter)
                .unused_parameter
            else
                .unused_local;
            if (!checks.contains(check)) continue;

            var span_value = span_mod.Span.zero;
            if (variable.origin != dfg_node.none and
                variable.origin < result.bonsai.nodeCount())
            {
                span_value = result.bonsai.spanAt(@intCast(variable.origin));
            }
            if (!span_value.hasSource()) {
                span_value = spanForNode(result, variable.value);
            }

            const function = if (variable.function < dfg.functions.items.len)
                nameText(&result.bonsai, dfg.functions.items[variable.function].name)
            else
                null;
            const symbol = if (variable.symbol < result.bonsai.identifierCount())
                result.bonsai.identifierValue(variable.symbol)
            else
                null;

            try pushDiagnostic(
                allocator,
                diagnostics,
                line_index,
                result,
                check,
                if (variable.origin == dfg_node.none or
                    variable.origin >= result.bonsai.nodeCount())
                    node.none
                else
                    @intCast(variable.origin),
                span_value,
                symbol,
                function,
            );
        }
    }

    if (checks.contains(.unused_value)) {
        var report = try dfg_walk.unusedValues(allocator, &index);
        defer report.deinit(allocator);

        for (report.values) |value_id| {
            const origin = dfg.originAt(value_id);
            const span_value = if (origin != dfg_node.none and
                origin < result.bonsai.nodeCount())
                result.bonsai.spanAt(@intCast(origin))
            else
                span_mod.Span.zero;

            var function: ?[]const u8 = null;
            for (dfg.functions.items) |range| {
                if (value_id >= range.value_start and value_id < range.value_end) {
                    function = nameText(&result.bonsai, range.name);
                    break;
                }
            }

            try pushDiagnostic(
                allocator,
                diagnostics,
                line_index,
                result,
                .unused_value,
                if (origin == dfg_node.none or origin >= result.bonsai.nodeCount())
                    node.none
                else
                    @intCast(origin),
                span_value,
                null,
                function,
            );
        }
    }
}

fn computeStats(result: *const Result) Stats {
    const cfg = &result.cfg.?;
    const dfg = &result.dfg.?;

    var unknown: usize = 0;
    var id: usize = 0;
    while (id < result.bonsai.nodeCount()) : (id += 1) {
        if (result.bonsai.kindAt(@intCast(id)) == .unknown) unknown += 1;
    }

    return .{
        .nodes = result.bonsai.nodeCount(),
        .blocks = result.bonsai.blockCount(),
        .cfg_blocks = cfg.blockCount(),
        .cfg_edges = cfg.edgeCount(),
        .cfg_functions = cfg.functions.items.len,
        .dfg_values = dfg.valueCount(),
        .dfg_functions = dfg.functionCount(),
        .dfg_operands = dfg.operandCount(),
        .dfg_operand_sizes = dfg.operandSizeCount(),
        .unknown_kinds = unknown,
    };
}

fn analyzeSource(source: []const u8, options: Options) !*Result {
    return run(std.testing.allocator, source, options);
}

fn findCheck(result: *const Result, check: Check) ?Diagnostic {
    for (result.diagnostics) |diagnostic| {
        if (diagnostic.check == check) return diagnostic;
    }
    return null;
}

test "reports unreachable code after return" {
    const source =
        \\package main
        \\func f() int {
        \\    return 1
        \\    x := 2
        \\    return x
        \\}
    ;

    const result = try analyzeSource(source, .{});
    defer result.deinit(std.testing.allocator);

    const diagnostic = findCheck(result, .unreachable_code) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), diagnostic.range.start.line);
    try std.testing.expectEqualStrings("<input>", diagnostic.file);
}

test "reports an unused local with a declaration span" {
    const source =
        \\package main
        \\func f() int {
        \\    used := 1
        \\    unused := 2
        \\    return used
        \\}
    ;

    const result = try analyzeSource(source, .{});
    defer result.deinit(std.testing.allocator);

    const diagnostic = findCheck(result, .unused_local) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("unused", diagnostic.symbol.?);
    try std.testing.expectEqual(@as(u32, 4), diagnostic.range.start.line);
    try std.testing.expectEqual(@as(u32, 5), diagnostic.range.start.column);
    try std.testing.expectEqualStrings("f", diagnostic.function.?);
}

test "go defaults skip unused parameters" {
    const source =
        \\package main
        \\func f(param int) int {
        \\    return 1
        \\}
    ;

    const result = try analyzeSource(source, .{});
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(findCheck(result, .unused_parameter) == null);
}

test "unused parameters can be requested explicitly" {
    const source =
        \\package main
        \\func f(param int) int {
        \\    return 1
        \\}
    ;

    const result = try analyzeSource(source, .{
        .checks = CheckSet.init(.{ .unused_parameter = true }),
    });
    defer result.deinit(std.testing.allocator);

    const diagnostic = findCheck(result, .unused_parameter) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("param", diagnostic.symbol.?);
}

test "empty checks avoid the span tape" {
    const source =
        \\package main
        \\func f() int {
        \\    return 1
        \\}
    ;

    const result = try analyzeSource(source, .{
        .checks = CheckSet.empty,
        .track_spans = false,
    });
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 0), result.diagnostics.len);
    try std.testing.expect(result.bonsai.spanTape() == null);
}

test "checks require spans when the tape is disabled" {
    const source =
        \\package main
        \\func f() int {
        \\    return 1
        \\}
    ;

    try std.testing.expectError(error.SpansRequired, analyzeSource(source, .{
        .track_spans = false,
    }));
}

test "invalid source still produces a result with parse_error" {
    const source = "package main\nfunc f( {";
    const result = try analyzeSource(source, .{});
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(result.parse_error);
}

test "spans expose raw source text for nodes" {
    const source =
        \\package main
        \\func f() int {
        \\    value := 42
        \\    return value
        \\}
    ;

    const result = try analyzeSource(source, .{});
    defer result.deinit(std.testing.allocator);

    var id: usize = 0;
    var found = false;
    while (id < result.bonsai.nodeCount()) : (id += 1) {
        if (result.bonsai.kindAt(@intCast(id)) != .numberLiteral) continue;
        try std.testing.expectEqualStrings("42", result.bonsai.textAt(@intCast(id)).?);
        found = true;
    }
    try std.testing.expect(found);
}

test "zig reports unreachable code after return" {
    const source =
        \\pub fn f() u32 {
        \\    return 1;
        \\    const x: u32 = 2;
        \\    return x;
        \\}
    ;
    const result = try analyzeSource(source, .{ .language = .zig });
    defer result.deinit(std.testing.allocator);

    const diagnostic = findCheck(result, .unreachable_code) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 3), diagnostic.range.start.line);
}

test "zig reports an unused local" {
    const source =
        \\pub fn f() u32 {
        \\    const used: u32 = 1;
        \\    const unused: u32 = 2;
        \\    return used;
        \\}
    ;
    const result = try analyzeSource(source, .{ .language = .zig });
    defer result.deinit(std.testing.allocator);

    const diagnostic = findCheck(result, .unused_local) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("unused", diagnostic.symbol.?);
    try std.testing.expectEqual(@as(u32, 3), diagnostic.range.start.line);
}

test "zig lowers loops, switches, and calls" {
    const source =
        \\fn add(a: u32, b: u32) u32 {
        \\    return a + b;
        \\}
        \\
        \\pub fn sum(xs: []const u32) u32 {
        \\    var total: u32 = 0;
        \\    for (xs) |x| {
        \\        total = add(total, x);
        \\    }
        \\    while (total > 100) {
        \\        total -= 1;
        \\    }
        \\    return switch (total) {
        \\        0 => 0,
        \\        else => total,
        \\    };
        \\}
    ;
    const result = try analyzeSource(source, .{ .language = .zig });
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(!result.parse_error);
    try std.testing.expectEqual(@as(usize, 0), result.stats.unknown_kinds);
    try std.testing.expect(result.stats.cfg_functions >= 2);
    try std.testing.expect(result.stats.cfg_blocks > 0);
    try std.testing.expect(result.stats.dfg_values > 0);
}

test "zig fixture lowers without unknown kinds" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "test_files/test.zig",
        std.testing.allocator,
        .limited(64 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);

    const result = try analyzeSource(source, .{ .language = .zig });
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(!result.parse_error);
    try std.testing.expectEqual(@as(usize, 0), result.stats.unknown_kinds);
    try std.testing.expect(result.stats.cfg_functions > 20);
    try std.testing.expect(result.stats.dfg_functions > 20);
}

test "c reports unreachable code after return" {
    const source =
        \\int f(void) {
        \\    return 1;
        \\    int x = 2;
        \\    return x;
        \\}
    ;
    const result = try analyzeSource(source, .{ .language = .c });
    defer result.deinit(std.testing.allocator);

    const diagnostic = findCheck(result, .unreachable_code) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 3), diagnostic.range.start.line);
}

test "c reports an unused local" {
    const source =
        \\int f(void) {
        \\    int used = 1;
        \\    int unused = 2;
        \\    return used;
        \\}
    ;
    const result = try analyzeSource(source, .{ .language = .c });
    defer result.deinit(std.testing.allocator);

    const diagnostic = findCheck(result, .unused_local) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("unused", diagnostic.symbol.?);
    try std.testing.expectEqual(@as(u32, 3), diagnostic.range.start.line);
}

test "c lowers loops, switches, and calls" {
    const source =
        \\int add(int a, int b) {
        \\    return a + b;
        \\}
        \\
        \\int sum(int *xs, int n) {
        \\    int total = 0;
        \\    for (int i = 0; i < n; i++) {
        \\        total = add(total, xs[i]);
        \\    }
        \\    while (total > 100) {
        \\        total -= 1;
        \\    }
        \\    switch (total) {
        \\    case 0:
        \\        total = 1;
        \\        break;
        \\    default:
        \\        total += 2;
        \\    }
        \\    return total;
        \\}
    ;
    const result = try analyzeSource(source, .{ .language = .c });
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(!result.parse_error);
    try std.testing.expectEqual(@as(usize, 0), result.stats.unknown_kinds);
    try std.testing.expect(result.stats.cfg_functions >= 2);
    try std.testing.expect(result.stats.cfg_blocks > 0);
    try std.testing.expect(result.stats.dfg_values > 0);
}

test "c fixture lowers without unknown kinds" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "test_files/test.c",
        std.testing.allocator,
        .limited(64 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);

    const result = try analyzeSource(source, .{ .language = .c });
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(!result.parse_error);
    try std.testing.expectEqual(@as(usize, 0), result.stats.unknown_kinds);
    try std.testing.expect(result.stats.cfg_functions >= 10);
    try std.testing.expect(result.stats.dfg_functions >= 10);
}
