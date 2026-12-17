const std = @import("std");
const analyze = @import("analyze.zig");

pub const schema = "z.analysis.v1";

pub const HumanOptions = struct {
    show_timing: bool = false,
    show_stats: bool = true,
};

pub fn writeHuman(
    writer: *std.Io.Writer,
    result: *const analyze.Result,
    options: HumanOptions,
) !void {
    try writer.print("File: {s}\n", .{result.path});
    try writer.print("Parse errors: {}\n", .{result.parse_error});

    if (options.show_stats) {
        try writer.print(
            "Bonsai: {d} nodes, {d} block sizes\n",
            .{ result.stats.nodes, result.stats.blocks },
        );
        try writer.print(
            "Cfg: {d} blocks, {d} edges, {d} functions\n",
            .{ result.stats.cfg_blocks, result.stats.cfg_edges, result.stats.cfg_functions },
        );

        const memory = result.dataflow().memoryReport();
        const bytes_per_value = if (result.stats.dfg_values == 0)
            @as(usize, 0)
        else
            memory.total_bytes / result.stats.dfg_values;

        try writer.print(
            "Dfg: {d} values, {d} functions, {d} operand sizes\n",
            .{ result.stats.dfg_values, result.stats.dfg_functions, result.stats.dfg_operand_sizes },
        );
        try writer.print(
            "Dfg memory: {d} bytes ({d} B/value)\n",
            .{ memory.total_bytes, bytes_per_value },
        );
        try writer.print("Unknown kinds: {d}\n", .{result.stats.unknown_kinds});
    }

    for (result.diagnostics) |diagnostic| {
        try writer.print(
            "{s}:{d}:{d}: ",
            .{
                diagnostic.file,
                diagnostic.range.start.line,
                diagnostic.range.start.column,
            },
        );
        try writeMessage(writer, diagnostic);
        try writer.writeByte('\n');
    }

    if (options.show_timing) {
        const timing = result.timings;
        try writer.print(
            "Timing: parse={d}us convert={d}us cfg={d}us dfg={d}us checks={d}us total={d}us\n",
            .{
                timing.parse_ns / std.time.ns_per_us,
                timing.convert_ns / std.time.ns_per_us,
                timing.cfg_ns / std.time.ns_per_us,
                timing.dfg_ns / std.time.ns_per_us,
                timing.checks_ns / std.time.ns_per_us,
                timing.total_ns / std.time.ns_per_us,
            },
        );
    }
}

fn checkName(check: analyze.Check) []const u8 {
    return switch (check) {
        .unreachable_code => "unreachable",
        .unused_local => "unused_local",
        .unused_parameter => "unused_parameter",
        .unused_value => "unused_value",
    };
}

fn writeMessage(writer: *std.Io.Writer, diagnostic: analyze.Diagnostic) !void {
    switch (diagnostic.check) {
        .unreachable_code => try writer.writeAll("unreachable code"),
        .unused_local => try writer.print(
            "declared and not used: {s}",
            .{diagnostic.symbol orelse "<unknown>"},
        ),
        .unused_parameter => try writer.print(
            "unused function parameter: {s}",
            .{diagnostic.symbol orelse "<unknown>"},
        ),
        .unused_value => try writer.writeAll("unused value"),
    }
}

pub fn writeJson(writer: *std.Io.Writer, result: *const analyze.Result) !void {
    var stream: std.json.Stringify = .{ .writer = writer };

    try stream.beginObject();
    try stream.objectField("schema");
    try stream.write(schema);
    try stream.objectField("file");
    try stream.write(result.path);
    try stream.objectField("language");
    try stream.write(@tagName(result.options.language));
    try stream.objectField("parse_error");
    try stream.write(result.parse_error);

    try stream.objectField("stats");
    try stream.beginObject();
    try writeField(&stream, "nodes", result.stats.nodes);
    try writeField(&stream, "blocks", result.stats.blocks);
    try writeField(&stream, "cfg_blocks", result.stats.cfg_blocks);
    try writeField(&stream, "cfg_edges", result.stats.cfg_edges);
    try writeField(&stream, "cfg_functions", result.stats.cfg_functions);
    try writeField(&stream, "dfg_values", result.stats.dfg_values);
    try writeField(&stream, "dfg_functions", result.stats.dfg_functions);
    try writeField(&stream, "dfg_operands", result.stats.dfg_operands);
    try writeField(&stream, "dfg_operand_sizes", result.stats.dfg_operand_sizes);
    try writeField(&stream, "unknown_kinds", result.stats.unknown_kinds);
    try stream.endObject();

    try stream.objectField("timings_ns");
    try stream.beginObject();
    try writeField(&stream, "parse", result.timings.parse_ns);
    try writeField(&stream, "convert", result.timings.convert_ns);
    try writeField(&stream, "cfg", result.timings.cfg_ns);
    try writeField(&stream, "dfg", result.timings.dfg_ns);
    try writeField(&stream, "checks", result.timings.checks_ns);
    try writeField(&stream, "total", result.timings.total_ns);
    try stream.endObject();

    try stream.objectField("diagnostics");
    try stream.beginArray();
    for (result.diagnostics) |diagnostic| {
        try stream.beginObject();
        try stream.objectField("check");
        try stream.write(checkName(diagnostic.check));
        try stream.objectField("file");
        try stream.write(diagnostic.file);
        try stream.objectField("line");
        try stream.write(diagnostic.range.start.line);
        try stream.objectField("column");
        try stream.write(diagnostic.range.start.column);
        try stream.objectField("end_line");
        try stream.write(diagnostic.range.end.line);
        try stream.objectField("end_column");
        try stream.write(diagnostic.range.end.column);
        try stream.objectField("node_kind");
        try stream.write(@tagName(diagnostic.node_kind));
        try stream.objectField("symbol");
        try stream.write(diagnostic.symbol);
        try stream.objectField("function");
        try stream.write(diagnostic.function);
        try stream.objectField("message");
        var message_buffer: [4096]u8 = undefined;
        var message_writer = std.Io.Writer.fixed(&message_buffer);
        var message: []const u8 = checkName(diagnostic.check);
        if (writeMessage(&message_writer, diagnostic)) |_| {
            message = message_writer.buffered();
        } else |_| {}
        try stream.write(message);
        try stream.endObject();
    }
    try stream.endArray();
    try stream.endObject();
    try writer.writeByte('\n');
}

fn writeField(stream: *std.json.Stringify, name: []const u8, value: anytype) !void {
    try stream.objectField(name);
    try stream.write(value);
}

test "json report round trips" {
    const source =
        \\package main
        \\func f() int {
        \\    used := 1
        \\    unused := 2
        \\    return used
        \\}
    ;

    const result = try analyze.run(std.testing.allocator, source, .{});
    defer result.deinit(std.testing.allocator);

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeJson(&out.writer, result);

    var parsed = try std.json.parseFromSlice(
        std.json.Value,
        std.testing.allocator,
        out.written(),
        .{},
    );
    defer parsed.deinit();

    try std.testing.expectEqualStrings("z.analysis.v1", parsed.value.object.get("schema").?.string);
    try std.testing.expectEqualStrings("<input>", parsed.value.object.get("file").?.string);

    const diagnostics = parsed.value.object.get("diagnostics").?.array;
    try std.testing.expectEqual(@as(usize, 1), diagnostics.items.len);

    const diagnostic = diagnostics.items[0].object;
    try std.testing.expectEqualStrings("unused_local", diagnostic.get("check").?.string);
    try std.testing.expectEqual(@as(i64, 4), diagnostic.get("line").?.integer);
    try std.testing.expectEqualStrings("unused", diagnostic.get("symbol").?.string);
    try std.testing.expectEqualStrings("f", diagnostic.get("function").?.string);
}

test "human report includes diagnostics" {
    const source =
        \\package main
        \\func f() int {
        \\    return 1
        \\}
    ;

    const result = try analyze.run(std.testing.allocator, source, .{});
    defer result.deinit(std.testing.allocator);

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeHuman(&out.writer, result, .{});

    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Bonsai:") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "<input>") != null);
}
