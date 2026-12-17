const std = @import("std");
const builtin = @import("builtin");
const Cancel = @import("cancel.zig").Cancel;
const client_mod = @import("client.zig");
const runner_mod = @import("runner.zig");
const state_mod = @import("state.zig");

const usage =
    \\Usage:
    \\  z-scrape <out-dir> <language>
    \\  z-scrape --out <dir> --language <lang> [options]
    \\
    \\Options:
    \\  --out <dir>              output directory (state.json and scraped trees)
    \\  --language <lang>        GitHub language filter, e.g. go, zig, c
    \\  --license <license>      repository license filter (default: mit)
    \\  --include <suffixes>     comma-separated path suffixes to download
    \\                           (default: .go,.mod,.sum,.py)
    \\  --workers <n>            concurrent repositories / HTTP requests (default: 4)
    \\  --max-pages <n>          maximum search result pages of 100 (default: 10)
    \\  -h, --help               show this help
    \\
    \\Authentication:
    \\  Set GITHUB_TOKEN (or GH_TOKEN) in the environment. Tokens are never
    \\  written to state.json.
    \\
;

var active_cancel: ?*Cancel = null;

test {
    _ = @import("api.zig");
    _ = @import("cancel.zig");
    _ = @import("client.zig");
    _ = @import("runner.zig");
    _ = @import("state.zig");
    _ = @import("store.zig");
}

fn handleSignal(_: std.posix.SIG) callconv(.c) void {
    if (active_cancel) |cancel| cancel.set();
}

fn installSignalHandlers(cancel: *Cancel) void {
    active_cancel = cancel;
    if (builtin.os.tag == .windows) return;

    const action: std.posix.Sigaction = .{
        .handler = .{ .handler = handleSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.INT, &action, null);
    std.posix.sigaction(std.posix.SIG.TERM, &action, null);
}

fn failUsage(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("error: " ++ fmt ++ "\n\n{s}", args ++ .{usage});
    std.process.exit(2);
}

fn writeUsage(init: std.process.Init) !void {
    var stdout_buffer: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout.interface.writeAll(usage);
    try stdout.flush();
}

const Cli = struct {
    out_dir: ?[]const u8 = null,
    language: ?[]const u8 = null,
    license: []const u8 = "mit",
    workers: usize = 4,
    max_pages: usize = 10,
    include_raw: ?[]const u8 = null,
    help: bool = false,
};

fn parseUsize(option: []const u8, value: []const u8) usize {
    return std.fmt.parseInt(usize, value, 10) catch {
        failUsage("{s} expects a positive integer, got '{s}'", .{ option, value });
    };
}

fn optionValue(args: anytype, arg: []const u8, inline_value: ?[]const u8) []const u8 {
    if (inline_value) |value| {
        if (value.len == 0) failUsage("{s} requires a value", .{arg});
        return value;
    }
    return args.next() orelse failUsage("{s} requires a value", .{arg});
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args.deinit();
    _ = args.next();

    var cli: Cli = .{};
    var positionals: std.ArrayList([]const u8) = .empty;
    defer positionals.deinit(allocator);

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--")) {
            while (args.next()) |rest| try positionals.append(allocator, rest);
            break;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            cli.help = true;
        } else if (std.mem.eql(u8, arg, "--out")) {
            cli.out_dir = optionValue(&args, "--out", null);
        } else if (std.mem.startsWith(u8, arg, "--out=")) {
            cli.out_dir = optionValue(&args, "--out", arg["--out=".len..]);
        } else if (std.mem.eql(u8, arg, "--language")) {
            cli.language = optionValue(&args, "--language", null);
        } else if (std.mem.startsWith(u8, arg, "--language=")) {
            cli.language = optionValue(&args, "--language", arg["--language=".len..]);
        } else if (std.mem.eql(u8, arg, "--license")) {
            cli.license = optionValue(&args, "--license", null);
        } else if (std.mem.startsWith(u8, arg, "--license=")) {
            cli.license = optionValue(&args, "--license", arg["--license=".len..]);
        } else if (std.mem.eql(u8, arg, "--include")) {
            cli.include_raw = optionValue(&args, "--include", null);
        } else if (std.mem.startsWith(u8, arg, "--include=")) {
            cli.include_raw = optionValue(&args, "--include", arg["--include=".len..]);
        } else if (std.mem.eql(u8, arg, "--workers")) {
            cli.workers = parseUsize("--workers", optionValue(&args, "--workers", null));
        } else if (std.mem.startsWith(u8, arg, "--workers=")) {
            cli.workers = parseUsize("--workers", arg["--workers=".len..]);
        } else if (std.mem.eql(u8, arg, "--max-pages")) {
            cli.max_pages = parseUsize("--max-pages", optionValue(&args, "--max-pages", null));
        } else if (std.mem.startsWith(u8, arg, "--max-pages=")) {
            cli.max_pages = parseUsize("--max-pages", arg["--max-pages=".len..]);
        } else if (std.mem.startsWith(u8, arg, "-")) {
            failUsage("unknown option '{s}'", .{arg});
        } else {
            try positionals.append(allocator, arg);
        }
    }

    if (cli.help) {
        try writeUsage(init);
        return;
    }

    if (positionals.items.len > 2) {
        failUsage("too many positional arguments", .{});
    }
    if (positionals.items.len >= 1) {
        if (cli.out_dir != null) failUsage("output directory specified more than once", .{});
        cli.out_dir = positionals.items[0];
    }
    if (positionals.items.len >= 2) {
        if (cli.language != null) failUsage("language specified more than once", .{});
        cli.language = positionals.items[1];
    }

    const out_dir = cli.out_dir orelse failUsage("missing output directory", .{});
    const language = cli.language orelse failUsage("missing language", .{});
    if (out_dir.len == 0) failUsage("output directory must not be empty", .{});
    if (language.len == 0) failUsage("language must not be empty", .{});
    if (cli.license.len == 0) failUsage("license must not be empty", .{});
    if (cli.workers == 0) failUsage("--workers must be at least 1", .{});
    if (cli.max_pages == 0) failUsage("--max-pages must be at least 1", .{});

    var include_list: std.ArrayList([]const u8) = .empty;
    defer include_list.deinit(allocator);
    var include_slice: ?[]const []const u8 = null;
    if (cli.include_raw) |raw| {
        var parts = std.mem.splitScalar(u8, raw, ',');
        while (parts.next()) |part_raw| {
            const part = std.mem.trim(u8, part_raw, " \t");
            if (part.len == 0) failUsage("--include contains an empty suffix", .{});
            try include_list.append(allocator, part);
        }
        include_slice = include_list.items;
    }

    const token = init.environ_map.get("GITHUB_TOKEN") orelse
        init.environ_map.get("GH_TOKEN") orelse {
        std.debug.print(
            "error: GitHub token required. Set GITHUB_TOKEN or GH_TOKEN in the environment.\n",
            .{},
        );
        std.process.exit(2);
    };
    if (token.len == 0) {
        std.debug.print("error: GITHUB_TOKEN/GH_TOKEN is empty.\n", .{});
        std.process.exit(2);
    }

    const io = init.io;
    std.Io.Dir.cwd().createDirPath(io, out_dir) catch |err| {
        std.debug.print("error: could not create output directory '{s}': {s}\n", .{
            out_dir,
            @errorName(err),
        });
        std.process.exit(1);
    };

    const state_path = try std.fs.path.join(allocator, &.{ out_dir, "state.json" });
    defer allocator.free(state_path);

    var state = state_mod.State.load(allocator, io, state_path) catch |err| {
        std.debug.print("error: failed to load state '{s}': {s}\n", .{ state_path, @errorName(err) });
        std.process.exit(1);
    };
    defer state.deinit();

    if (state.ignored_legacy_credentials) {
        std.log.warn(
            "legacy state contained an api_key field; it was ignored and will not be written back",
            .{},
        );
    }

    state.configure(out_dir, include_slice) catch |err| {
        std.debug.print("error: failed to configure state: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    if (state.save(io, state_path)) |_| {} else |err| {
        std.debug.print("error: failed to save state '{s}': {s}\n", .{ state_path, @errorName(err) });
        std.process.exit(1);
    }

    var cancel: Cancel = .{};
    installSignalHandlers(&cancel);

    var client = client_mod.Client.init(
        allocator,
        io,
        token,
        &cancel,
        .{},
    ) catch |err| {
        std.debug.print("error: failed to initialize HTTP client: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    defer client.deinit();

    const config: runner_mod.Config = .{
        .out_dir = out_dir,
        .language = language,
        .license = cli.license,
        .workers = cli.workers,
        .max_pages = cli.max_pages,
    };

    var runner = runner_mod.Runner.init(
        allocator,
        io,
        &state,
        state_path,
        &client,
        &cancel,
        config,
    );

    var exit_code: u8 = 0;
    runner.run() catch |err| {
        if (err == error.Canceled) {
            std.log.info("cancellation requested; saving completed progress", .{});
            exit_code = 130;
        } else {
            std.log.err("scraper failed: {s}", .{@errorName(err)});
            exit_code = 1;
        }
    };

    state.save(io, state_path) catch |err| {
        std.log.err("failed to save final state '{s}': {s}", .{ state_path, @errorName(err) });
        if (exit_code == 0) exit_code = 1;
    };

    if (exit_code != 0) std.process.exit(exit_code);
}
