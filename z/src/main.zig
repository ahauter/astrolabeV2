const std = @import("std");
const z = @import("z");

const default_path =
    "../data/go/ollama/175a3cfd685552e57f9b07ffdf797664e948456b/format/format.go";

const usage =
    \\Usage: z [options] [path ...]
    \\
    \\Options:
    \\  --unused                  unreachable + unused locals (Go default)
    \\  --checks=<list>           unreachable,unused,unused-parameter,unused-values
    \\  --lang=<go|zig|c>         source language (default: by file extension)
    \\  --json                    JSON output (array when multiple inputs)
    \\  --jsonl                   one JSON object per input
    \\  --timing                  include phase timings
    \\  --no-spans                disable the span tape (requires empty checks)
    \\  --fail-on-diagnostics     exit 1 if any diagnostic is reported
    \\  --manifest=<path>         read newline-delimited source paths
    \\  -h, --help                show this help
    \\
;

const Format = enum { human, json, jsonl };

const analyzer_count = @typeInfo(z.analyze.Language).@"enum".field_names.len;

const Config = struct {
    format: Format = .human,
    checks: ?z.analyze.CheckSet = null,
    language: ?z.analyze.Language = null,
    show_timing: bool = false,
    track_spans: bool = true,
    fail_on_diagnostics: bool = false,
    max_source_bytes: usize = 64 * 1024 * 1024,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args.deinit();
    _ = args.next();

    var config = Config{};
    var paths = std.ArrayList([]const u8).empty;
    defer paths.deinit(allocator);
    var manifest_contents = std.ArrayList([]u8).empty;
    defer {
        for (manifest_contents.items) |content| allocator.free(content);
        manifest_contents.deinit(allocator);
    }

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--")) {
            while (args.next()) |rest| try paths.append(allocator, rest);
            break;
        } else if (std.mem.eql(u8, arg, "--unused")) {
            config.checks = z.analyze.CheckSet.init(.{
                .unreachable_code = true,
                .unused_local = true,
            });
        } else if (std.mem.eql(u8, arg, "--json")) {
            config.format = .json;
        } else if (std.mem.eql(u8, arg, "--jsonl")) {
            config.format = .jsonl;
        } else if (std.mem.eql(u8, arg, "--timing")) {
            config.show_timing = true;
        } else if (std.mem.eql(u8, arg, "--no-spans")) {
            config.track_spans = false;
        } else if (std.mem.eql(u8, arg, "--fail-on-diagnostics")) {
            config.fail_on_diagnostics = true;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try writeUsage(init);
            return;
        } else if (std.mem.startsWith(u8, arg, "--checks=")) {
            config.checks = parseChecks(arg["--checks=".len..]) catch {
                std.debug.print("error: unknown check in '{s}'\n", .{arg});
                std.process.exit(2);
            };
        } else if (std.mem.eql(u8, arg, "--checks")) {
            const value = args.next() orelse {
                std.debug.print("error: --checks requires a value\n", .{});
                std.process.exit(2);
            };
            config.checks = parseChecks(value) catch {
                std.debug.print("error: unknown check in '{s}'\n", .{value});
                std.process.exit(2);
            };
        } else if (std.mem.startsWith(u8, arg, "--lang=")) {
            config.language = parseLanguage(arg["--lang=".len..]) catch {
                std.debug.print("error: unsupported language '{s}'\n", .{arg["--lang=".len..]});
                std.process.exit(2);
            };
        } else if (std.mem.eql(u8, arg, "--lang")) {
            const value = args.next() orelse {
                std.debug.print("error: --lang requires a value\n", .{});
                std.process.exit(2);
            };
            config.language = parseLanguage(value) catch {
                std.debug.print("error: unsupported language '{s}'\n", .{value});
                std.process.exit(2);
            };
        } else if (std.mem.startsWith(u8, arg, "--manifest=")) {
            try appendManifest(allocator, init, &paths, &manifest_contents, arg["--manifest=".len..]);
        } else if (std.mem.eql(u8, arg, "--manifest")) {
            const value = args.next() orelse {
                std.debug.print("error: --manifest requires a value\n", .{});
                std.process.exit(2);
            };
            try appendManifest(allocator, init, &paths, &manifest_contents, value);
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("error: unknown option '{s}'\n\n{s}", .{ arg, usage });
            std.process.exit(2);
        } else {
            try paths.append(allocator, arg);
        }
    }

    if (paths.items.len == 0) {
        try paths.append(allocator, switch (config.language orelse .go) {
            .go => default_path,
            .zig => "test_files/test.zig",
            .c => "test_files/test.c",
        });
    }

    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    defer stdout.flush() catch {};

    var analyzers: [analyzer_count]?z.analyze.Analyzer = @splat(null);
    defer {
        for (&analyzers) |*slot| {
            if (slot.*) |*analyzer| analyzer.deinit();
        }
    }

    const multiple = paths.items.len > 1;
    if (config.format == .json and multiple) try stdout.interface.writeByte('[');

    var exit_code: u8 = 0;
    var emitted: usize = 0;
    for (paths.items) |path| {
        const source = std.Io.Dir.cwd().readFileAlloc(
            init.io,
            path,
            allocator,
            .limited(config.max_source_bytes),
        ) catch |err| {
            std.debug.print("error: {s}: {s}\n", .{ path, @errorName(err) });
            exit_code = 1;
            continue;
        };
        defer allocator.free(source);

        const language = config.language orelse detectLanguage(path) orelse {
            std.debug.print(
                "error: {s}: unknown source language (use --lang=<go|zig|c>)\n",
                .{path},
            );
            exit_code = 1;
            continue;
        };
        const analyzer = ensureAnalyzer(&analyzers, allocator, init.io, config, language) catch |err| {
            std.debug.print("error: {s}: {s}\n", .{ path, @errorName(err) });
            exit_code = 1;
            continue;
        };

        analyzer.options.source_path = path;
        const result = analyzer.analyze(source) catch |err| {
            std.debug.print("error: {s}: {s}\n", .{ path, @errorName(err) });
            exit_code = 1;
            continue;
        };
        defer result.deinit();

        if (config.fail_on_diagnostics and result.diagnostics.len > 0) exit_code = 1;

        switch (config.format) {
            .human => try z.report.writeHuman(
                &stdout.interface,
                result,
                .{ .show_timing = config.show_timing },
            ),
            .json => {
                if (multiple and emitted > 0) try stdout.interface.writeByte(',');
                try z.report.writeJson(&stdout.interface, result);
            },
            .jsonl => try z.report.writeJson(&stdout.interface, result),
        }
        emitted += 1;
    }

    if (config.format == .json and multiple) try stdout.interface.writeByte(']');
    if (config.format == .json and multiple) try stdout.interface.writeByte('\n');

    try stdout.flush();
    if (exit_code != 0) std.process.exit(exit_code);
}

fn writeUsage(init: std.process.Init) !void {
    var stdout_buffer: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout.interface.writeAll(usage);
    try stdout.flush();
}

fn appendManifest(
    allocator: std.mem.Allocator,
    init: std.process.Init,
    paths: *std.ArrayList([]const u8),
    manifest_contents: *std.ArrayList([]u8),
    manifest_path: []const u8,
) !void {
    const content = try std.Io.Dir.cwd().readFileAlloc(
        init.io,
        manifest_path,
        allocator,
        .limited(16 * 1024 * 1024),
    );
    manifest_contents.append(allocator, content) catch |err| {
        allocator.free(content);
        return err;
    };

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        try paths.append(allocator, line);
    }
}

fn parseLanguage(value: []const u8) !z.analyze.Language {
    if (std.mem.eql(u8, value, "go")) return .go;
    if (std.mem.eql(u8, value, "zig")) return .zig;
    if (std.mem.eql(u8, value, "c")) return .c;
    return error.UnknownLanguage;
}

fn detectLanguage(path: []const u8) ?z.analyze.Language {
    const extension = std.fs.path.extension(path);
    if (std.mem.eql(u8, extension, ".go")) return .go;
    if (std.mem.eql(u8, extension, ".zig")) return .zig;
    if (std.mem.eql(u8, extension, ".c") or std.mem.eql(u8, extension, ".h")) return .c;
    return null;
}

fn ensureAnalyzer(
    analyzers: *[analyzer_count]?z.analyze.Analyzer,
    allocator: std.mem.Allocator,
    io: std.Io,
    config: Config,
    language: z.analyze.Language,
) !*z.analyze.Analyzer {
    const index = @backingInt(language);
    if (analyzers[index] == null) {
        analyzers[index] = try z.analyze.Analyzer.init(allocator, .{
            .io = io,
            .checks = config.checks,
            .track_spans = config.track_spans,
            .language = language,
        });
    }
    return &analyzers[index].?;
}

fn parseChecks(value: []const u8) !z.analyze.CheckSet {
    var set = z.analyze.CheckSet.empty;
    var it = std.mem.splitScalar(u8, value, ',');
    while (it.next()) |raw| {
        const token = std.mem.trim(u8, raw, " \t");
        if (token.len == 0) continue;
        if (std.mem.eql(u8, token, "unreachable")) {
            set.insert(.unreachable_code);
        } else if (std.mem.eql(u8, token, "unused") or
            std.mem.eql(u8, token, "unused-local") or
            std.mem.eql(u8, token, "unused-locals"))
        {
            set.insert(.unused_local);
        } else if (std.mem.eql(u8, token, "unused-parameter") or
            std.mem.eql(u8, token, "unused-parameters"))
        {
            set.insert(.unused_parameter);
        } else if (std.mem.eql(u8, token, "unused-value") or
            std.mem.eql(u8, token, "unused-values"))
        {
            set.insert(.unused_value);
        } else if (std.mem.eql(u8, token, "all")) {
            set = z.analyze.CheckSet.full;
        } else {
            return error.UnknownCheck;
        }
    }
    return set;
}

test "detect language by extension" {
    try std.testing.expectEqual(z.analyze.Language.go, detectLanguage("main.go").?);
    try std.testing.expectEqual(z.analyze.Language.zig, detectLanguage("main.zig").?);
    try std.testing.expectEqual(z.analyze.Language.c, detectLanguage("main.c").?);
    try std.testing.expectEqual(z.analyze.Language.c, detectLanguage("main.h").?);
    try std.testing.expect(detectLanguage("main.rs") == null);
}

test "parse language names" {
    try std.testing.expectEqual(z.analyze.Language.go, try parseLanguage("go"));
    try std.testing.expectEqual(z.analyze.Language.zig, try parseLanguage("zig"));
    try std.testing.expectEqual(z.analyze.Language.c, try parseLanguage("c"));
    try std.testing.expectError(error.UnknownLanguage, parseLanguage("rust"));
}
