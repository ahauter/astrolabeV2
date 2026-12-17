const std = @import("std");
const z = @import("z");

const usage =
    \\Usage: z-validate [options]
    \\
    \\Differential checks against the Go toolchain:
    \\  - unreachable: go vet -json -unreachable ./...
    \\  - unused locals: go build -gcflags=all=-e -o /dev/null ./...
    \\
    \\Options:
    \\  --module=<dir>        module to validate (default: ..)
    \\  --corpus=<dir>        recursively find go.mod files instead
    \\  --max-modules=<n>     limit modules from --corpus (0 = unlimited, default 1)
    \\  --max-files=<n>       limit files per module (0 = unlimited)
    \\  --network             allow module downloads (default: offline)
    \\  --strict              exit 1 when any mismatch is found
    \\  --verbose             print per-module diagnostics
    \\  -h, --help
    \\
;

const Config = struct {
    module: []const u8 = ".",
    corpus: ?[]const u8 = null,
    max_modules: usize = 1,
    max_files: usize = 0,
    network: bool = false,
    strict: bool = false,
    verbose: bool = false,
};

const Diag = struct {
    file: []const u8,
    line: u32,
    symbol: ?[]const u8 = null,
};

const Compare = struct {
    tp: usize = 0,
    fp: usize = 0,
    fn_: usize = 0,

    fn add(self: *Compare, other: Compare) void {
        self.tp += other.tp;
        self.fp += other.fp;
        self.fn_ += other.fn_;
    }

    fn precision(self: Compare) f64 {
        const denom = self.tp + self.fp;
        if (denom == 0) return 1.0;
        return @as(f64, @floatFromInt(self.tp)) / @as(f64, @floatFromInt(denom));
    }

    fn recall(self: Compare) f64 {
        const denom = self.tp + self.fn_;
        if (denom == 0) return 1.0;
        return @as(f64, @floatFromInt(self.tp)) / @as(f64, @floatFromInt(denom));
    }
};

const ModuleResult = struct {
    module: []const u8,
    files: usize = 0,
    failed_files: usize = 0,
    unreachable_cmp: Compare = .{},
    unused_cmp: Compare = .{},
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();

    var config = Config{};
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer args.deinit();
    _ = args.next();

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try writeUsage(init);
            return;
        } else if (std.mem.eql(u8, arg, "--network")) {
            config.network = true;
        } else if (std.mem.eql(u8, arg, "--strict")) {
            config.strict = true;
        } else if (std.mem.eql(u8, arg, "--verbose")) {
            config.verbose = true;
        } else if (std.mem.eql(u8, arg, "--module")) {
            config.module = args.next() orelse {
                try usageError(init, "--module requires a value");
                return;
            };
        } else if (std.mem.startsWith(u8, arg, "--module=")) {
            config.module = arg["--module=".len..];
        } else if (std.mem.eql(u8, arg, "--corpus")) {
            config.corpus = args.next() orelse {
                try usageError(init, "--corpus requires a value");
                return;
            };
        } else if (std.mem.startsWith(u8, arg, "--corpus=")) {
            config.corpus = arg["--corpus=".len..];
        } else if (std.mem.eql(u8, arg, "--max-modules")) {
            config.max_modules = try parseIntArg(init, args.next(), "--max-modules");
        } else if (std.mem.startsWith(u8, arg, "--max-modules=")) {
            config.max_modules = try parseIntArg(init, arg["--max-modules=".len..], "--max-modules");
        } else if (std.mem.eql(u8, arg, "--max-files")) {
            config.max_files = try parseIntArg(init, args.next(), "--max-files");
        } else if (std.mem.startsWith(u8, arg, "--max-files=")) {
            config.max_files = try parseIntArg(init, arg["--max-files=".len..], "--max-files");
        } else {
            try usageError(init, arg);
            return;
        }
    }

    var env = try init.environ_map.clone(gpa);
    defer env.deinit();
    try env.put("GOTOOLCHAIN", "auto");
    if (!config.network) {
        try env.put("GOPROXY", "off");
        try env.put("GOFLAGS", "-mod=readonly");
    } else {
        try env.put("GOFLAGS", "-mod=mod");
    }

    const cwd = try std.process.currentPathAlloc(init.io, arena);
    var modules = std.ArrayList([]const u8).empty;
    defer modules.deinit(gpa);
    if (config.corpus) |corpus| {
        const root = try std.fs.path.resolveAlloc(arena, &.{ cwd, corpus });
        try discoverModules(gpa, init.io, arena, &modules, root, config.max_modules);
    } else {
        try modules.append(gpa, try std.fs.path.resolveAlloc(arena, &.{ cwd, config.module }));
    }

    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    defer stdout.flush() catch {};
    const writer = &stdout.interface;

    var total_unreachable = Compare{};
    var total_unused = Compare{};
    var total_files: usize = 0;
    var total_failed: usize = 0;

    for (modules.items) |module_dir| {
        const result = runModule(
            gpa,
            init.io,
            arena,
            &env,
            module_dir,
            config,
            writer,
        ) catch |err| {
            try writer.print("Module: {s}\n", .{module_dir});
            try writer.print("  skipped: {s}\n", .{@errorName(err)});
            continue;
        };
        total_unreachable.add(result.unreachable_cmp);
        total_unused.add(result.unused_cmp);
        total_files += result.files;
        total_failed += result.failed_files;
    }

    try writer.print("\nTotals: {d} files ({d} unreadable)\n", .{ total_files, total_failed });
    try printCompare(writer, "unreachable", total_unreachable);
    try printCompare(writer, "unused", total_unused);
    try stdout.flush();

    if (config.strict and total_unreachable.fp + total_unreachable.fn_ +
        total_unused.fp + total_unused.fn_ > 0)
    {
        std.process.exit(1);
    }
}

fn runModule(
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.mem.Allocator,
    env: *const std.process.Environ.Map,
    module_dir: []const u8,
    config: Config,
    writer: *std.Io.Writer,
) !ModuleResult {
    var packages = try listPackages(gpa, io, arena, env, module_dir);
    defer packages.deinit(gpa);

    var result = ModuleResult{ .module = module_dir, .files = packages.files.items.len };

    var ref_unreachable = std.StringHashMap(void).init(gpa);
    defer ref_unreachable.deinit();
    var ref_unused = std.StringHashMap(void).init(gpa);
    defer ref_unused.deinit();

    try collectReferenceUnreachable(gpa, io, arena, env, module_dir, packages.dirs.items, &ref_unreachable);
    try collectReferenceUnused(gpa, io, arena, env, module_dir, packages.dirs.items, &ref_unused);

    var ours_unreachable = std.StringHashMap(void).init(gpa);
    defer ours_unreachable.deinit();
    var ours_unused = std.StringHashMap(void).init(gpa);
    defer ours_unused.deinit();

    for (packages.files.items) |file| {
        const source = std.Io.Dir.cwd().readFileAlloc(
            io,
            file,
            gpa,
            .limited(64 * 1024 * 1024),
        ) catch {
            result.failed_files += 1;
            continue;
        };
        defer gpa.free(source);

        const analyzed = z.analyze.run(gpa, source, .{ .source_path = file }) catch {
            result.failed_files += 1;
            continue;
        };
        defer analyzed.deinit(gpa);

        for (analyzed.diagnostics) |diagnostic| {
            switch (diagnostic.check) {
                .unreachable_code => {
                    const key = try makeKey(arena, file, diagnostic.range.start.line, null);
                    try ours_unreachable.put(key, {});
                },
                .unused_local => {
                    const key = try makeKey(
                        arena,
                        file,
                        diagnostic.range.start.line,
                        diagnostic.symbol,
                    );
                    try ours_unused.put(key, {});
                },
                else => {},
            }
        }
    }

    result.unreachable_cmp = compareSets(&ref_unreachable, &ours_unreachable);

    result.unused_cmp = compareSets(&ref_unused, &ours_unused);

    try writer.print("Module: {s}\n", .{module_dir});
    try writer.print("  files: {d} ({d} unreadable)\n", .{ result.files, result.failed_files });
    try writer.print(
        "  unreachable: ref={d} ours={d}\n",
        .{ ref_unreachable.count(), ours_unreachable.count() },
    );
    try printCompare(writer, "unreachable", result.unreachable_cmp);
    try writer.print(
        "  unused: ref={d} ours={d}\n",
        .{ ref_unused.count(), ours_unused.count() },
    );
    try printCompare(writer, "unused", result.unused_cmp);

    if (config.verbose) {
        try printMismatches(writer, "unreachable FP", &ref_unreachable, &ours_unreachable, false);
        try printMismatches(writer, "unreachable FN", &ref_unreachable, &ours_unreachable, true);
        try printMismatches(writer, "unused FP", &ref_unused, &ours_unused, false);
        try printMismatches(writer, "unused FN", &ref_unused, &ours_unused, true);
    }

    return result;
}

const PackageList = struct {
    files: std.ArrayList([]const u8),
    dirs: std.ArrayList([]const u8),

    fn deinit(self: *PackageList, gpa: std.mem.Allocator) void {
        self.files.deinit(gpa);
        self.dirs.deinit(gpa);
    }
};

fn listPackages(
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.mem.Allocator,
    env: *const std.process.Environ.Map,
    module_dir: []const u8,
) !PackageList {
    const template =
        "{{if and (not .Error) (not .DepsErrors)}}" ++
        "{{.Dir}}{{\"\\n\"}}" ++
        "{{range .GoFiles}}{{$.Dir}}/{{.}}{{\"\\n\"}}{{end}}" ++
        "{{range .CgoFiles}}{{$.Dir}}/{{.}}{{\"\\n\"}}{{end}}" ++
        "{{end}}";

    const run_result = try std.process.run(gpa, io, .{
        .argv = &.{ "go", "list", "-e", "-f", template, "./..." },
        .cwd = .{ .path = module_dir },
        .environ_map = env,
    });
    defer gpa.free(run_result.stdout);
    defer gpa.free(run_result.stderr);

    var files = std.ArrayList([]const u8).empty;
    errdefer files.deinit(gpa);
    var dirs = std.ArrayList([]const u8).empty;
    errdefer dirs.deinit(gpa);

    var seen_files = std.StringHashMap(void).init(gpa);
    defer seen_files.deinit();
    var seen_dirs = std.StringHashMap(void).init(gpa);
    defer seen_dirs.deinit();

    var lines = std.mem.splitScalar(u8, run_result.stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.endsWith(u8, line, ".go")) {
            if (seen_files.contains(line)) continue;
            try seen_files.put(try arena.dupe(u8, line), {});
            try files.append(gpa, try arena.dupe(u8, line));
        } else {
            if (seen_dirs.contains(line)) continue;
            try seen_dirs.put(try arena.dupe(u8, line), {});
            try dirs.append(gpa, try arena.dupe(u8, line));
        }
    }

    return .{ .files = files, .dirs = dirs };
}

fn collectReferenceUnreachable(
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.mem.Allocator,
    env: *const std.process.Environ.Map,
    module_dir: []const u8,
    package_dirs: []const []const u8,
    set: *std.StringHashMap(void),
) !void {
    if (package_dirs.len == 0) return;

    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(gpa);
    try argv.appendSlice(gpa, &.{ "go", "vet", "-json", "-unreachable" });
    try argv.appendSlice(gpa, package_dirs);

    const run_result = std.process.run(gpa, io, .{
        .argv = argv.items,
        .cwd = .{ .path = module_dir },
        .environ_map = env,
        .stderr_limit = .limited(64 * 1024 * 1024),
    }) catch return;
    defer gpa.free(run_result.stdout);
    defer gpa.free(run_result.stderr);

    const raw = if (run_result.stderr.len > 0) run_result.stderr else run_result.stdout;
    const start = std.mem.indexOfScalar(u8, raw, '{') orelse return;

    var parsed = std.json.parseFromSlice(
        std.json.Value,
        gpa,
        raw[start..],
        .{},
    ) catch return;
    defer parsed.deinit();

    switch (parsed.value) {
        .object => |packages| {
            var package_it = packages.iterator();
            while (package_it.next()) |package_entry| {
                switch (package_entry.value_ptr.*) {
                    .object => |analyzers| {
                        const unreachable_value = analyzers.get("unreachable") orelse continue;
                        switch (unreachable_value) {
                            .array => |items| {
                                for (items.items) |item| {
                                    const posn = item.object.get("posn") orelse continue;
                                    const pos = parsePos(posn.string) orelse continue;
                                    const file = try resolveFile(arena, module_dir, pos.file);
                                    const key = try makeKey(arena, file, pos.line, null);
                                    try set.put(key, {});
                                }
                            },
                            else => {},
                        }
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
}

fn collectReferenceUnused(
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.mem.Allocator,
    env: *const std.process.Environ.Map,
    module_dir: []const u8,
    package_dirs: []const []const u8,
    set: *std.StringHashMap(void),
) !void {
    if (package_dirs.len == 0) return;

    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(gpa);
    try argv.appendSlice(gpa, &.{ "go", "build", "-gcflags=all=-e", "-o", "/dev/null" });
    try argv.appendSlice(gpa, package_dirs);

    const run_result = std.process.run(gpa, io, .{
        .argv = argv.items,
        .cwd = .{ .path = module_dir },
        .environ_map = env,
        .stderr_limit = .limited(64 * 1024 * 1024),
    }) catch return;
    defer gpa.free(run_result.stdout);
    defer gpa.free(run_result.stderr);

    var lines = std.mem.splitScalar(u8, run_result.stderr, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;

        const split = std.mem.indexOf(u8, line, ": ") orelse continue;
        const posn = line[0..split];
        const message = line[split + 2 ..];

        var symbol: []const u8 = undefined;
        if (std.mem.endsWith(u8, message, " declared and not used")) {
            symbol = message[0 .. message.len - " declared and not used".len];
        } else if (std.mem.startsWith(u8, message, "declared and not used: ")) {
            symbol = message["declared and not used: ".len..];
        } else {
            continue;
        }
        if (symbol.len == 0) continue;

        const pos = parsePos(posn) orelse continue;
        const file = try resolveFile(arena, module_dir, pos.file);
        const key = try makeKey(arena, file, pos.line, symbol);
        try set.put(key, {});
    }
}

const Pos = struct {
    file: []const u8,
    line: u32,
    column: u32,
};

fn parsePos(raw: []const u8) ?Pos {
    const last = std.mem.lastIndexOfScalar(u8, raw, ':') orelse return null;
    const previous = std.mem.lastIndexOfScalar(u8, raw[0..last], ':') orelse return null;
    const line = std.fmt.parseInt(u32, raw[previous + 1 .. last], 10) catch return null;
    const column = std.fmt.parseInt(u32, raw[last + 1 ..], 10) catch return null;
    return .{ .file = raw[0..previous], .line = line, .column = column };
}

fn resolveFile(arena: std.mem.Allocator, module_dir: []const u8, file: []const u8) ![]const u8 {
    if (std.fs.path.isAbsolute(file)) return std.fs.path.resolveAlloc(arena, &.{file});
    return std.fs.path.resolveAlloc(arena, &.{ module_dir, file });
}

fn makeKey(
    allocator: std.mem.Allocator,
    file: []const u8,
    line: u32,
    symbol: ?[]const u8,
) ![]const u8 {
    if (symbol) |value| {
        return std.fmt.allocPrint(allocator, "{s}:{d}:{s}", .{ file, line, value });
    }
    return std.fmt.allocPrint(allocator, "{s}:{d}", .{ file, line });
}

fn compareSets(ref: *const std.StringHashMap(void), ours: *const std.StringHashMap(void)) Compare {
    var result = Compare{};
    var ours_it = ours.iterator();
    while (ours_it.next()) |entry| {
        if (ref.contains(entry.key_ptr.*)) {
            result.tp += 1;
        } else {
            result.fp += 1;
        }
    }

    var ref_it = ref.iterator();
    while (ref_it.next()) |entry| {
        if (!ours.contains(entry.key_ptr.*)) result.fn_ += 1;
    }
    return result;
}

fn printCompare(writer: *std.Io.Writer, label: []const u8, compare: Compare) !void {
    try writer.print(
        "  {s}: tp={d} fp={d} fn={d} precision={d:.3} recall={d:.3}\n",
        .{ label, compare.tp, compare.fp, compare.fn_, compare.precision(), compare.recall() },
    );
}

fn printMismatches(
    writer: *std.Io.Writer,
    label: []const u8,
    ref: *const std.StringHashMap(void),
    ours: *const std.StringHashMap(void),
    missing: bool,
) !void {
    const primary = if (missing) ref else ours;
    const secondary = if (missing) ours else ref;
    var printed: usize = 0;
    var it = primary.iterator();
    while (it.next()) |entry| {
        if (secondary.contains(entry.key_ptr.*)) continue;
        if (printed >= 20) {
            try writer.print("    {s}: ...\n", .{label});
            return;
        }
        try writer.print("    {s}: {s}\n", .{ label, entry.key_ptr.* });
        printed += 1;
    }
}

fn discoverModules(
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.mem.Allocator,
    modules: *std.ArrayList([]const u8),
    root: []const u8,
    max_modules: usize,
) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);

    var walker = try dir.walk(gpa);
    defer walker.deinit();

    var seen = std.StringHashMap(void).init(gpa);
    defer seen.deinit();

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.eql(u8, entry.basename, "go.mod")) continue;

        const module_dir = try std.fs.path.resolveAlloc(arena, &.{
            root,
            std.fs.path.dirname(entry.path) orelse ".",
        });
        if (seen.contains(module_dir)) continue;
        try seen.put(module_dir, {});
        try modules.append(gpa, module_dir);

        if (max_modules != 0 and modules.items.len >= max_modules) return;
    }
}

fn parseIntArg(init: std.process.Init, value: ?[]const u8, name: []const u8) !usize {
    const raw = value orelse {
        try usageError(init, name);
        return 0;
    };
    return std.fmt.parseInt(usize, raw, 10) catch {
        try usageError(init, name);
        return 0;
    };
}

fn usageError(init: std.process.Init, message: []const u8) !void {
    var stderr_buffer: [2048]u8 = undefined;
    var stderr = std.Io.File.stderr().writer(init.io, &stderr_buffer);
    try stderr.interface.print("error: {s}\n\n{s}", .{ message, usage });
    try stderr.flush();
}

fn writeUsage(init: std.process.Init) !void {
    var stdout_buffer: [2048]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout.interface.writeAll(usage);
    try stdout.flush();
}
