//! Zig tree-sitter frontend.
//!
//! Converts a Zig concrete syntax tree into the language-neutral Bonsai tape
//! consumed by the CFG and DFG builders. Most leaves and operators are mapped
//! through the shared tables in `tree_sitter.zig`; the Zig-specific expression
//! forms (if/for/while/switch/catch, payload captures, container declarations)
//! are lowered here.

const std = @import("std");
const ts = @import("tree-sitter");
const node = @import("node.zig");
const bonsai = @import("bonsai.zig");
const span = @import("span.zig");
const common = @import("tree_sitter.zig");

pub const Value = common.Value;
pub const BlockValue = common.BlockValue;
pub const Options = common.Options;
pub const Bonsai = bonsai.Bonsai;

pub fn fromTree(
    allocator: std.mem.Allocator,
    tree: *const ts.Tree,
    source: []const u8,
    options: Options,
) !Bonsai {
    var result = Bonsai.init(allocator);
    errdefer result.deinit();
    if (options.track_spans) try result.enableSpanTape(source);

    var converter = Converter{
        .out = &result,
        .source = source,
        .options = options,
    };

    _ = try converter.convertRoot(tree.rootNode());
    try result.validate();
    return result;
}

const Converter = struct {
    out: *Bonsai,
    source: []const u8,
    options: Options,

    fn textOf(self: *Converter, ts_node: ts.Node) []const u8 {
        const start: usize = ts_node.startByte();
        const end: usize = ts_node.endByte();
        if (start > end or end > self.source.len) return "";
        return self.source[start..end];
    }

    fn spanOf(ts_node: ts.Node) span.Span {
        return .{
            .start = @intCast(ts_node.startByte()),
            .end = @intCast(ts_node.endByte()),
        };
    }

    fn convertRoot(self: *Converter, ts_node: ts.Node) !node.Id {
        const previous_span = self.out.current_span;
        self.out.current_span = spanOf(ts_node);
        defer self.out.current_span = previous_span;

        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertSequence(ts_node, &values);

        const size: node.BlockSize = @intCast(values.items.len);
        return self.out.appendNodeWithBlocks(.root, .{}, node.none_data, &.{size});
    }

    fn convertSequence(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const count = ts_node.childCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (child.isNamed()) {
                try self.convertInto(child, values);
            } else {
                _ = try self.appendTokenChild(child, values);
            }
        }
    }

    fn convertBlock(self: *Converter, ts_node: ts.Node) !BlockValue {
        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertSequence(ts_node, &values);
        return .{ .size = @intCast(values.items.len) };
    }

    fn convertAsBlock(self: *Converter, ts_node: ts.Node) !BlockValue {
        const name = ts_node.kind();
        if (std.mem.eql(u8, name, "block_expression")) {
            if (firstNamedOfKind(ts_node, "block")) |block_node| {
                return self.convertBlock(block_node);
            }
        }
        if (common.isSequenceKind(name)) return self.convertBlock(ts_node);

        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertInto(ts_node, &values);
        return .{ .size = @intCast(values.items.len) };
    }

    fn convertSingle(self: *Converter, ts_node: ts.Node) !Value {
        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertInto(ts_node, &values);

        if (values.items.len == 1) return values.items[0];

        if (values.items.len == 0) {
            const id = try self.out.appendNone();
            return .{ .node = id };
        }

        const id = try self.out.appendNodeWithBlocks(
            .tupleLiteral,
            .{},
            node.none_data,
            &.{@intCast(values.items.len)},
        );
        return .{ .node = id };
    }

    fn appendTokenChild(
        self: *Converter,
        child: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const text = self.textOf(child);
        if (std.mem.eql(u8, text, "null") or std.mem.eql(u8, text, "undefined")) {
            const id = try self.out.appendNode(.nullLiteral, .{}, node.none_data);
            try values.append(self.out.allocator, .{ .node = id });
            return true;
        }
        if (std.mem.eql(u8, text, "true") or std.mem.eql(u8, text, "false")) {
            const truth = std.mem.eql(u8, text, "true");
            const id = try self.out.appendNode(.boolLiteral, .{}, @intFromBool(truth));
            try values.append(self.out.allocator, .{ .node = id });
            return true;
        }
        if (std.mem.eql(u8, text, "unreachable")) {
            _ = try self.out.appendNone();
            const id = try self.out.appendNode(.throwStatement, .{}, node.none_data);
            try values.append(self.out.allocator, .{ .node = id });
            return true;
        }
        if (isAny(text, &.{ "void", "anytype", "noreturn" })) {
            const id = try self.out.appendNode(
                .typeIdentifier,
                .{},
                try self.out.internIdentifier(text),
            );
            try values.append(self.out.allocator, .{ .node = id });
            return true;
        }
        return false;
    }

    fn appendTokenValue(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const count = ts_node.childCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (child.isNamed()) continue;
            if (try self.appendTokenChild(child, values)) return true;
        }
        return false;
    }

    fn convertOptionalSingle(self: *Converter, maybe_ts: ?ts.Node) !void {
        if (maybe_ts) |ts_node| {
            _ = try self.convertSingle(ts_node);
        } else {
            _ = try self.out.appendNone();
        }
    }

    fn convertOptionalValue(self: *Converter, ts_node: ts.Node, maybe_ts: ?ts.Node) !void {
        if (maybe_ts) |child| {
            _ = try self.convertSingle(child);
            return;
        }
        var token_values = std.ArrayList(Value).empty;
        defer token_values.deinit(self.out.allocator);
        if (!(try self.appendTokenValue(ts_node, &token_values))) {
            _ = try self.out.appendNone();
        }
    }

    fn convertOpaque(self: *Converter, ts_node: ts.Node) !Value {
        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertSequence(ts_node, &values);

        const data = try self.out.internOpaqueKind(ts_node.kind());
        const id = try self.out.appendNodeWithBlocks(
            .unknown,
            .{},
            data,
            &.{@intCast(values.items.len)},
        );
        return .{ .node = id };
    }

    fn convertOpaqueInto(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const value = try self.convertOpaque(ts_node);
        try values.append(self.out.allocator, value);
    }

    fn appendLeaf(
        self: *Converter,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        data: u32,
    ) !void {
        const id = try self.out.appendNode(kind, .{}, data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertInto(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) anyerror!void {
        if (ts_node.isExtra() and !self.options.include_extras) return;

        const previous_span = self.out.current_span;
        self.out.current_span = spanOf(ts_node);
        defer self.out.current_span = previous_span;

        const name = ts_node.kind();

        // ── leaves ───────────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "identifier")) {
            return self.appendLeaf(values, .identifier, try self.out.internIdentifier(self.textOf(ts_node)));
        }
        if (std.mem.eql(u8, name, "builtin_identifier")) {
            return self.appendLeaf(values, .identifier, try self.out.internIdentifier(self.textOf(ts_node)));
        }
        if (isAny(name, &.{ "builtin_type", "error_type", "anyframe_type", "anyframe", "error_union_type", "error_set_declaration" })) {
            return self.appendLeaf(values, .typeIdentifier, try self.out.internIdentifier(self.textOf(ts_node)));
        }
        if (isAny(name, &.{ "string", "string_content", "escape_sequence" })) {
            return self.appendLeaf(values, .stringLiteral, try self.out.internStringLiteral(self.textOf(ts_node)));
        }
        if (std.mem.eql(u8, name, "multiline_string")) {
            return self.appendLeaf(values, .stringLiteral, try self.out.internStringLiteral(self.textOf(ts_node)));
        }
        if (isAny(name, &.{ "character", "character_content" })) {
            return self.appendLeaf(values, .charLiteral, try self.out.internStringLiteral(self.textOf(ts_node)));
        }
        if (isAny(name, &.{ "integer", "float" })) {
            return self.appendLeaf(values, .numberLiteral, try self.out.internNumberLiteral(self.textOf(ts_node)));
        }
        if (std.mem.eql(u8, name, "boolean")) {
            const truth = std.mem.eql(u8, self.textOf(ts_node), "true");
            return self.appendLeaf(values, .boolLiteral, @intFromBool(truth));
        }
        if (isAny(name, &.{ "null", "undefined" })) {
            return self.appendLeaf(values, .nullLiteral, node.none_data);
        }
        if (std.mem.eql(u8, name, "comment")) {
            return self.appendLeaf(values, .comment, try self.out.internStringLiteral(self.textOf(ts_node)));
        }

        // ── transparent wrappers ─────────────────────────────────────────
        if (isAny(name, &.{
            "expression_statement",
            "parenthesized_expression",
            "comptime_expression",
            "nosuspend_expression",
            "resume_expression",
            "async_expression",
            "comptime_statement",
            "nosuspend_statement",
            "suspend_statement",
            "comptime_declaration",
            "type_expression",
            "primary_type_expression",
            "if_type_expression",
            "comptime_type_expression",
            "labeled_type_expression",
        })) {
            return self.convertSequence(ts_node, values);
        }

        // ── labels ───────────────────────────────────────────────────────
        if (isAny(name, &.{ "block_label", "break_label" })) {
            const identifier = firstNamed(ts_node);
            try self.convertOptionalSingle(identifier);
            const id = try self.out.appendNode(.label, .{}, node.none_data);
            try values.append(self.out.allocator, .{ .node = id });
            return;
        }

        // ── blocks ───────────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "block")) {
            const block = try self.convertBlock(ts_node);
            const id = try self.out.appendNodeWithBlocks(
                .blockStatement,
                .{},
                node.none_data,
                &.{block.size},
            );
            try values.append(self.out.allocator, .{ .node = id });
            return;
        }
        if (std.mem.eql(u8, name, "block_expression")) {
            const block = try self.convertAsBlock(ts_node);
            const id = try self.out.appendNodeWithBlocks(
                .blockExpression,
                .{},
                node.none_data,
                &.{block.size},
            );
            try values.append(self.out.allocator, .{ .node = id });
            return;
        }

        // ── declarations ─────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "function_declaration")) {
            return self.convertFunction(ts_node, values, false);
        }
        if (std.mem.eql(u8, name, "test_declaration")) {
            return self.convertFunction(ts_node, values, true);
        }
        if (std.mem.eql(u8, name, "function_signature")) {
            return self.convertFunctionSignature(ts_node, values);
        }
        if (std.mem.eql(u8, name, "parameter")) {
            return self.convertParameter(ts_node, values);
        }
        if (std.mem.eql(u8, name, "variable_declaration")) {
            return self.convertVariableDeclaration(ts_node, values);
        }
        if (std.mem.eql(u8, name, "container_field")) {
            return self.convertContainerField(ts_node, values);
        }
        if (std.mem.eql(u8, name, "struct_declaration") or
            std.mem.eql(u8, name, "anonymous_struct_initializer"))
        {
            return self.convertTypeDeclaration(ts_node, values, .structDeclaration);
        }
        if (std.mem.eql(u8, name, "union_declaration") or
            std.mem.eql(u8, name, "opaque_declaration"))
        {
            return self.convertTypeDeclaration(ts_node, values, .structDeclaration);
        }
        if (std.mem.eql(u8, name, "enum_declaration")) {
            return self.convertTypeDeclaration(ts_node, values, .enumDeclaration);
        }
        if (std.mem.eql(u8, name, "using_namespace_declaration")) {
            return self.convertUsingNamespace(ts_node, values);
        }

        // ── control flow ─────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "if_statement")) {
            return self.convertIfStatement(ts_node, values);
        }
        if (std.mem.eql(u8, name, "if_expression")) {
            return self.convertIfExpression(ts_node, values);
        }
        if (std.mem.eql(u8, name, "while_statement") or
            std.mem.eql(u8, name, "while_expression"))
        {
            return self.convertWhile(ts_node, values);
        }
        if (std.mem.eql(u8, name, "for_statement") or
            std.mem.eql(u8, name, "for_expression"))
        {
            return self.convertFor(ts_node, values);
        }
        if (std.mem.eql(u8, name, "switch_expression")) {
            return self.convertSwitch(ts_node, values);
        }
        if (std.mem.eql(u8, name, "switch_case")) {
            return self.convertSwitchCase(ts_node, values);
        }
        if (std.mem.eql(u8, name, "labeled_statement")) {
            return self.convertLabeledStatement(ts_node, values);
        }
        if (std.mem.eql(u8, name, "return_expression")) {
            return self.convertOptionalChild(values, .returnStatement, ts_node);
        }
        if (std.mem.eql(u8, name, "break_expression")) {
            return self.convertBreakContinue(values, .breakStatement, ts_node);
        }
        if (std.mem.eql(u8, name, "continue_expression")) {
            return self.convertBreakContinue(values, .continueStatement, ts_node);
        }
        if (std.mem.eql(u8, name, "defer_statement") or
            std.mem.eql(u8, name, "errdefer_statement"))
        {
            return self.convertDefer(ts_node, values);
        }
        if (std.mem.eql(u8, name, "catch_expression")) {
            return self.convertCatch(ts_node, values);
        }
        if (std.mem.eql(u8, name, "try_expression") or
            std.mem.eql(u8, name, "null_coercion_expression"))
        {
            return self.convertUnaryWrapper(values, .other, ts_node);
        }
        if (std.mem.eql(u8, name, "dereference_expression")) {
            return self.convertUnaryWrapper(values, .deref, ts_node);
        }
        if (std.mem.eql(u8, name, "await_expression")) {
            return self.convertUnaryKind(values, .awaitExpression, ts_node);
        }

        // ── expressions ──────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "assignment_expression")) {
            return self.convertAssignment(ts_node, values);
        }
        if (std.mem.eql(u8, name, "binary_expression")) {
            return self.convertBinary(ts_node, values);
        }
        if (std.mem.eql(u8, name, "unary_expression")) {
            return self.convertUnary(ts_node, values);
        }
        if (std.mem.eql(u8, name, "call_expression")) {
            return self.convertCall(ts_node, values);
        }
        if (std.mem.eql(u8, name, "builtin_function")) {
            return self.convertBuiltinCall(ts_node, values);
        }
        if (std.mem.eql(u8, name, "field_expression")) {
            return self.convertMemberAccess(ts_node, values);
        }
        if (std.mem.eql(u8, name, "index_expression")) {
            return self.convertIndex(ts_node, values);
        }
        if (std.mem.eql(u8, name, "range_expression")) {
            return self.convertRange(ts_node, values);
        }
        if (std.mem.eql(u8, name, "struct_initializer")) {
            return self.convertStructInitializer(ts_node, values);
        }
        if (std.mem.eql(u8, name, "initializer_list")) {
            return self.convertInitializerList(ts_node, values);
        }
        if (std.mem.eql(u8, name, "field_initializer")) {
            return self.convertFieldInitializer(ts_node, values);
        }

        // ── types ────────────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "pointer_type")) {
            return self.convertUnaryType(ts_node, values, .pointerType);
        }
        if (std.mem.eql(u8, name, "nullable_type")) {
            return self.convertUnaryType(ts_node, values, .pointerType);
        }
        if (std.mem.eql(u8, name, "slice_type")) {
            return self.convertUnaryType(ts_node, values, .sliceType);
        }
        if (std.mem.eql(u8, name, "array_type")) {
            return self.convertArrayType(ts_node, values);
        }

        const mapped = common.kindForName(name);
        if (mapped != .unknown and node.shape(mapped).arity == 0) {
            return self.convertMappedLeaf(ts_node, values, mapped);
        }

        return self.convertOpaqueInto(ts_node, values);
    }

    fn convertMappedLeaf(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        kind: node.Kind,
    ) !void {
        switch (kind) {
            .identifier, .typeIdentifier => {
                return self.appendLeaf(values, kind, try self.out.internIdentifier(self.textOf(ts_node)));
            },
            .stringLiteral, .charLiteral => {
                return self.appendLeaf(values, kind, try self.out.internStringLiteral(self.textOf(ts_node)));
            },
            .numberLiteral => {
                return self.appendLeaf(values, kind, try self.out.internNumberLiteral(self.textOf(ts_node)));
            },
            .boolLiteral => {
                const truth = std.mem.eql(u8, self.textOf(ts_node), "true");
                return self.appendLeaf(values, kind, @intFromBool(truth));
            },
            .nullLiteral, .iota => {
                return self.appendLeaf(values, kind, node.none_data);
            },
            .comment => {
                return self.appendLeaf(values, kind, try self.out.internStringLiteral(self.textOf(ts_node)));
            },
            else => return self.convertOpaqueInto(ts_node, values),
        }
    }

    fn convertFunction(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        is_test: bool,
    ) !void {
        const name_node = if (is_test)
            firstNamedOfKind(ts_node, "string") orelse firstNamedOfKind(ts_node, "identifier")
        else
            field(ts_node, "name") orelse firstNamedOfKind(ts_node, "identifier");

        const params_node = firstNamedOfKind(ts_node, "parameters");
        const return_node = field(ts_node, "type");
        const body_node = field(ts_node, "body") orelse firstNamedOfKind(ts_node, "block");

        try self.convertOptionalSingle(name_node);

        const params_block = if (params_node) |params_ts|
            try self.convertAsBlock(params_ts)
        else
            BlockValue{ .size = 0 };

        try self.convertOptionalValue(ts_node, return_node);

        const body_block = if (body_node) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const flags: node.Flags = .{
            .is_public = hasToken(self, ts_node, "pub"),
            .is_exported = hasToken(self, ts_node, "export"),
            .is_async = hasToken(self, ts_node, "async"),
        };
        const id = try self.out.appendNodeWithBlocks(
            .function,
            flags,
            node.none_data,
            &.{ params_block.size, body_block.size },
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertFunctionSignature(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const params_node = firstNamedOfKind(ts_node, "parameters");
        const return_node = field(ts_node, "type");

        const params_block = if (params_node) |params_ts|
            try self.convertAsBlock(params_ts)
        else
            BlockValue{ .size = 0 };

        try self.convertOptionalValue(ts_node, return_node);

        const id = try self.out.appendNodeWithBlocks(
            .functionType,
            .{},
            node.none_data,
            &.{params_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertParameter(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const name_node = field(ts_node, "name");
        const type_node = field(ts_node, "type");

        try self.convertOptionalSingle(name_node);
        try self.convertOptionalSingle(type_node);
        _ = try self.out.appendNone();

        const id = try self.out.appendNode(.parameter, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertVariableDeclaration(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const name_node = firstNamedOfKind(ts_node, "identifier");
        const type_node = field(ts_node, "type");
        const value_node = lastValueChild(ts_node, name_node, type_node);

        try self.convertOptionalSingle(name_node);
        try self.convertOptionalValue(ts_node, type_node);
        try self.convertOptionalValue(ts_node, value_node);

        const flags: node.Flags = .{
            .is_const = hasToken(self, ts_node, "const"),
            .is_mut = hasToken(self, ts_node, "var"),
        };
        const id = try self.out.appendNode(.variableDeclaration, flags, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertContainerField(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const name_node = field(ts_node, "name") orelse firstNamed(ts_node);
        const type_node = field(ts_node, "type");
        const value_node = lastValueChild(ts_node, name_node, type_node);

        try self.convertOptionalSingle(name_node);
        try self.convertOptionalValue(ts_node, type_node);
        try self.convertOptionalValue(ts_node, value_node);

        const id = try self.out.appendNode(.variableDeclaration, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertTypeDeclaration(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        kind: node.Kind,
    ) !void {
        _ = try self.out.appendNone();

        var body_values = std.ArrayList(Value).empty;
        defer body_values.deinit(self.out.allocator);
        try self.convertSequence(ts_node, &body_values);

        const id = try self.out.appendNodeWithBlocks(
            kind,
            .{},
            node.none_data,
            &.{ 0, @intCast(body_values.items.len) },
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertUsingNamespace(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        _ = try self.out.appendNone();
        try self.convertOptionalSingle(firstNonHelper(ts_node));

        const id = try self.out.appendNode(.importDeclaration, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertIfStatement(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const condition = field(ts_node, "condition") orelse firstNonHelper(ts_node) orelse {
            return self.convertOpaqueInto(ts_node, values);
        };
        const body = field(ts_node, "body") orelse firstNonHelperNotEqual(ts_node, condition);

        _ = try self.convertSingle(condition);
        const then_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const if_id = try self.out.appendNodeWithBlocks(
            .ifStatement,
            .{},
            node.none_data,
            &.{then_block.size},
        );
        try values.append(self.out.allocator, .{ .node = if_id });

        if (firstNamedOfKind(ts_node, "else_clause")) |else_clause| {
            const alternative = field(else_clause, "alternative") orelse firstNonHelper(else_clause);
            const else_block = if (alternative) |alt|
                try self.convertAsBlock(alt)
            else
                BlockValue{ .size = 0 };
            const else_id = try self.out.appendNodeWithBlocks(
                .elseStatement,
                .{},
                node.none_data,
                &.{else_block.size},
            );
            try values.append(self.out.allocator, .{ .node = else_id });
        }
    }

    fn convertIfExpression(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const condition = field(ts_node, "condition") orelse firstNonHelper(ts_node) orelse {
            return self.convertOpaqueInto(ts_node, values);
        };

        var then_node: ?ts.Node = null;
        var else_node: ?ts.Node = null;
        var expressions = std.ArrayList(ts.Node).empty;
        defer expressions.deinit(self.out.allocator);
        try self.collectExpressions(ts_node, &expressions);
        for (expressions.items) |child| {
            if (child.eql(condition)) continue;
            if (then_node == null) {
                then_node = child;
            } else if (else_node == null) {
                else_node = child;
            }
        }

        _ = try self.convertSingle(condition);
        try self.convertOptionalSingle(then_node);
        try self.convertOptionalSingle(else_node);

        const id = try self.out.appendNode(.conditionalExpression, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertWhile(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const condition = field(ts_node, "condition");
        var body = field(ts_node, "body");
        if (body == null) {
            body = firstNonHelperNotEqual(ts_node, condition);
        }

        try self.convertOptionalSingle(condition);

        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .whileLoop,
            .{},
            node.none_data,
            &.{body_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });

        if (firstNamedOfKind(ts_node, "else_clause")) |else_clause| {
            const alternative = field(else_clause, "alternative") orelse firstNonHelper(else_clause);
            const else_block = if (alternative) |alt|
                try self.convertAsBlock(alt)
            else
                BlockValue{ .size = 0 };
            const else_id = try self.out.appendNodeWithBlocks(
                .elseStatement,
                .{},
                node.none_data,
                &.{else_block.size},
            );
            try values.append(self.out.allocator, .{ .node = else_id });
        }
    }

    fn convertFor(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const body = field(ts_node, "body") orelse lastNonHelper(ts_node);
        const payload_node = firstNamedOfKind(ts_node, "payload");

        try self.convertPayload(payload_node);

        var expressions = std.ArrayList(ts.Node).empty;
        defer expressions.deinit(self.out.allocator);
        try self.collectExpressions(ts_node, &expressions);

        var iterables = std.ArrayList(ts.Node).empty;
        defer iterables.deinit(self.out.allocator);
        for (expressions.items) |child| {
            if (body) |body_ts| {
                if (child.eql(body_ts)) continue;
            }
            try iterables.append(self.out.allocator, child);
        }

        if (iterables.items.len == 0) {
            _ = try self.out.appendNone();
        } else if (iterables.items.len == 1) {
            _ = try self.convertSingle(iterables.items[0]);
        } else if (iterables.items.len == 2 and hasToken(self, ts_node, "..")) {
            _ = try self.convertSingle(iterables.items[0]);
            _ = try self.convertSingle(iterables.items[1]);
            _ = try self.out.appendNode(.rangeExpression, .{}, node.none_data);
        } else {
            for (iterables.items) |child| {
                _ = try self.convertSingle(child);
            }
            _ = try self.out.appendNodeWithBlocks(
                .tupleLiteral,
                .{},
                node.none_data,
                &.{@intCast(iterables.items.len)},
            );
        }

        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .forEachLoop,
            .{},
            node.none_data,
            &.{body_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });

        if (firstNamedOfKind(ts_node, "else_clause")) |else_clause| {
            const alternative = field(else_clause, "alternative") orelse firstNonHelper(else_clause);
            const else_block = if (alternative) |alt|
                try self.convertAsBlock(alt)
            else
                BlockValue{ .size = 0 };
            const else_id = try self.out.appendNodeWithBlocks(
                .elseStatement,
                .{},
                node.none_data,
                &.{else_block.size},
            );
            try values.append(self.out.allocator, .{ .node = else_id });
        }
    }

    fn convertPayload(self: *Converter, payload_node: ?ts.Node) !void {
        const payload = payload_node orelse {
            _ = try self.out.appendNone();
            return;
        };

        var count: usize = 0;
        const child_count = payload.namedChildCount();
        var i: u32 = 0;
        while (i < child_count) : (i += 1) {
            const child = payload.namedChild(i) orelse continue;
            if (!isIdentifierKind(child.kind())) continue;
            _ = try self.convertSingle(child);
            count += 1;
        }

        if (count == 0) {
            _ = try self.out.appendNone();
        } else if (count > 1) {
            _ = try self.out.appendNodeWithBlocks(
                .tupleLiteral,
                .{},
                node.none_data,
                &.{@intCast(count)},
            );
        }
    }

    fn convertSwitch(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const subject = firstNonHelper(ts_node);
        try self.convertOptionalSingle(subject);

        var case_values = std.ArrayList(Value).empty;
        defer case_values.deinit(self.out.allocator);

        const child_count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < child_count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (!std.mem.eql(u8, child.kind(), "switch_case")) continue;
            try self.convertSwitchCase(child, &case_values);
        }

        const id = try self.out.appendNodeWithBlocks(
            .switchStatement,
            .{},
            node.none_data,
            &.{@intCast(case_values.items.len)},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertSwitchCase(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        var expressions = std.ArrayList(ts.Node).empty;
        defer expressions.deinit(self.out.allocator);
        try self.collectExpressions(ts_node, &expressions);

        if (expressions.items.len == 0) {
            var body_values = std.ArrayList(Value).empty;
            defer body_values.deinit(self.out.allocator);
            _ = try self.appendTokenValue(ts_node, &body_values);
            const id = try self.out.appendNodeWithBlocks(
                .defaultCase,
                .{},
                node.none_data,
                &.{@intCast(body_values.items.len)},
            );
            try values.append(self.out.allocator, .{ .node = id });
            return;
        }

        if (expressions.items.len == 1) {
            const body_block = try self.convertAsBlock(expressions.items[0]);
            const id = try self.out.appendNodeWithBlocks(
                .defaultCase,
                .{},
                node.none_data,
                &.{body_block.size},
            );
            try values.append(self.out.allocator, .{ .node = id });
            return;
        }

        const body_node = expressions.items[expressions.items.len - 1];
        const patterns = expressions.items[0 .. expressions.items.len - 1];

        if (patterns.len == 1) {
            _ = try self.convertSingle(patterns[0]);
        } else {
            for (patterns) |pattern| {
                _ = try self.convertSingle(pattern);
            }
            _ = try self.out.appendNodeWithBlocks(
                .tupleLiteral,
                .{},
                node.none_data,
                &.{@intCast(patterns.len)},
            );
        }

        const body_block = try self.convertAsBlock(body_node);
        const id = try self.out.appendNodeWithBlocks(
            .caseStatement,
            .{},
            node.none_data,
            &.{body_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertLabeledStatement(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const label_node = firstNamedOfKind(ts_node, "block_label");

        // The Zig grammar wraps every `for`/`while` in a labeled_statement,
        // even when no label is present. Unwrap the transparent case.
        if (label_node == null) {
            if (firstNonHelper(ts_node)) |statement_ts| {
                return self.convertInto(statement_ts, values);
            }
            return;
        }

        // The CFG builder expects the label slot to be the raw identifier.
        const label_value = firstNamed(label_node.?) orelse label_node.?;
        try self.convertOptionalSingle(label_value);

        var statement: ?ts.Node = null;
        const child_count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < child_count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (label_node) |label| {
                if (child.eql(label)) continue;
            }
            statement = child;
            break;
        }

        const statement_block = if (statement) |stmt|
            try self.convertAsBlock(stmt)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .labeledStatement,
            .{},
            node.none_data,
            &.{statement_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertOptionalChild(
        self: *Converter,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
    ) !void {
        if (firstNonHelper(ts_node)) |child| {
            _ = try self.convertSingle(child);
        } else {
            var token_values = std.ArrayList(Value).empty;
            defer token_values.deinit(self.out.allocator);
            if (!(try self.appendTokenValue(ts_node, &token_values))) {
                _ = try self.out.appendNone();
            }
        }
        const id = try self.out.appendNode(kind, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertBreakContinue(
        self: *Converter,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
    ) !void {
        if (firstNonHelper(ts_node)) |child| {
            _ = try self.convertSingle(child);
        } else {
            var token_values = std.ArrayList(Value).empty;
            defer token_values.deinit(self.out.allocator);
            if (!(try self.appendTokenValue(ts_node, &token_values))) {
                _ = try self.out.appendNone();
            }
        }
        const id = try self.out.appendNode(kind, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertDefer(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(firstNonHelper(ts_node));
        const id = try self.out.appendNode(.deferStatement, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertCatch(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        var expressions = std.ArrayList(ts.Node).empty;
        defer expressions.deinit(self.out.allocator);
        try self.collectExpressions(ts_node, &expressions);

        const left = if (expressions.items.len > 0) expressions.items[0] else null;
        const right = if (expressions.items.len > 1) expressions.items[1] else null;

        const body_size: node.BlockSize = if (left != null) blk: {
            _ = try self.convertSingle(left.?);
            break :blk 1;
        } else 0;

        const catch_size: node.BlockSize = if (right != null) blk: {
            _ = try self.convertSingle(right.?);
            break :blk 1;
        } else 0;

        const id = try self.out.appendNodeWithBlocks(
            .tryStatement,
            .{},
            node.none_data,
            &.{ body_size, catch_size, 0 },
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertUnaryWrapper(
        self: *Converter,
        values: *std.ArrayList(Value),
        operator: node.Operator,
        ts_node: ts.Node,
    ) !void {
        try self.convertOptionalSingle(firstNonHelper(ts_node));
        const id = try self.out.appendNode(.unaryExpression, .{}, @backingInt(operator));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertUnaryKind(
        self: *Converter,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
    ) !void {
        try self.convertOptionalSingle(firstNonHelper(ts_node));
        const id = try self.out.appendNode(kind, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertAssignment(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const left = field(ts_node, "left") orelse namedAt(ts_node, 0);
        const right = field(ts_node, "right") orelse namedAt(ts_node, 1);
        if (left == null or right == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        const operator = findOperator(self, ts_node, common.assignmentOperatorForText) orelse .assign;
        _ = try self.convertSingle(left.?);
        _ = try self.convertSingle(right.?);

        const id = try self.out.appendNode(.assignment, .{}, @backingInt(operator));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertBinary(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const left = field(ts_node, "left") orelse namedAt(ts_node, 0);
        const right = field(ts_node, "right") orelse namedAt(ts_node, 1);
        if (left == null or right == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        const operator = findOperator(self, ts_node, common.binaryOperatorForText) orelse .other;
        _ = try self.convertSingle(left.?);
        _ = try self.convertSingle(right.?);

        const id = try self.out.appendNode(.binaryExpression, .{}, @backingInt(operator));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertUnary(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const argument = field(ts_node, "argument") orelse firstNonHelper(ts_node);
        if (argument == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        const operator = findOperator(self, ts_node, common.unaryOperatorForText) orelse .other;
        _ = try self.convertSingle(argument.?);

        const id = try self.out.appendNode(.unaryExpression, .{}, @backingInt(operator));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertCall(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const callee = field(ts_node, "function") orelse firstNonHelper(ts_node) orelse {
            return self.convertOpaqueInto(ts_node, values);
        };
        const arguments = field(ts_node, "arguments") orelse firstNamedOfKind(ts_node, "arguments");

        _ = try self.convertSingle(callee);

        var args_block = BlockValue{ .size = 0 };
        if (arguments) |args_ts| {
            args_block = try self.convertAsBlock(args_ts);
        } else {
            // Plain Zig call_expression inlines its argument list, so gather
            // every named child other than the callee.
            var arg_values = std.ArrayList(Value).empty;
            defer arg_values.deinit(self.out.allocator);

            const count = ts_node.namedChildCount();
            var i: u32 = 0;
            while (i < count) : (i += 1) {
                const child = ts_node.namedChild(i) orelse continue;
                if (child.eql(callee)) continue;
                if (child.isExtra()) continue;
                try self.convertInto(child, &arg_values);
            }
            args_block = .{ .size = @intCast(arg_values.items.len) };
        }

        const id = try self.out.appendNodeWithBlocks(
            .call,
            .{},
            node.none_data,
            &.{args_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertBuiltinCall(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const callee = firstNamedOfKind(ts_node, "builtin_identifier") orelse firstNonHelper(ts_node) orelse {
            return self.convertOpaqueInto(ts_node, values);
        };
        const arguments = firstNamedOfKind(ts_node, "arguments");

        if (std.mem.eql(u8, callee.kind(), "arguments")) {
            return self.convertOpaqueInto(ts_node, values);
        }

        _ = try self.convertSingle(callee);

        const args_block = if (arguments) |args_ts|
            try self.convertAsBlock(args_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .call,
            .{},
            node.none_data,
            &.{args_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertMemberAccess(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const object = field(ts_node, "object");
        const member = field(ts_node, "member") orelse lastNamed(ts_node);

        if (object) |object_ts| {
            _ = try self.convertSingle(object_ts);
            if (member) |member_ts| {
                _ = try self.convertSingle(member_ts);
            } else {
                _ = try self.out.appendNone();
            }

            const id = try self.out.appendNode(.memberAccess, .{}, node.none_data);
            try values.append(self.out.allocator, .{ .node = id });
            return;
        }

        if (member) |member_ts| {
            return self.convertInto(member_ts, values);
        }
        const none_id = try self.out.appendNone();
        try values.append(self.out.allocator, .{ .node = none_id });
    }

    fn convertIndex(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const object = field(ts_node, "object") orelse namedAt(ts_node, 0);
        const index = field(ts_node, "index") orelse namedAt(ts_node, 1);
        if (object == null or index == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        _ = try self.convertSingle(object.?);
        _ = try self.convertSingle(index.?);

        const id = try self.out.appendNode(.indexAccess, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertRange(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(field(ts_node, "left"));
        try self.convertOptionalSingle(field(ts_node, "right"));

        const id = try self.out.appendNode(.rangeExpression, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertStructInitializer(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const type_node = firstNamedOfKind(ts_node, "primary_type_expression") orelse firstNonHelper(ts_node);
        const init_node = firstNamedOfKind(ts_node, "initializer_list");

        try self.convertOptionalSingle(type_node);

        const body_block = if (init_node) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .compositeLiteral,
            .{},
            node.none_data,
            &.{body_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertInitializerList(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        var elements = std.ArrayList(Value).empty;
        defer elements.deinit(self.out.allocator);

        try self.convertSequence(ts_node, &elements);

        const id = try self.out.appendNodeWithBlocks(
            .mapLiteral,
            .{},
            node.none_data,
            &.{@intCast(elements.items.len)},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertFieldInitializer(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const name_node = firstNamedOfKind(ts_node, "identifier") orelse firstNonHelper(ts_node);
        const value_node = lastNonHelper(ts_node);

        try self.convertOptionalSingle(name_node);
        try self.convertOptionalSingle(value_node);

        const id = try self.out.appendNode(.keyValuePair, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertUnaryType(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        kind: node.Kind,
    ) !void {
        try self.convertOptionalSingle(lastNonHelper(ts_node));
        const id = try self.out.appendNode(kind, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertArrayType(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const length_node = firstNonHelper(ts_node);
        const element_node = lastNonHelper(ts_node);

        try self.convertOptionalSingle(length_node);
        try self.convertOptionalSingle(element_node);

        const id = try self.out.appendNode(.arrayType, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn collectExpressions(self: *Converter, ts_node: ts.Node, out: *std.ArrayList(ts.Node)) !void {
        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (isHelperKind(child.kind())) continue;
            try out.append(self.out.allocator, child);
        }
    }
};

fn isIdentifierKind(name: []const u8) bool {
    return std.mem.eql(u8, name, "identifier") or
        std.mem.eql(u8, name, "builtin_identifier");
}

fn isHelperKind(name: []const u8) bool {
    return isAny(name, &.{
        "payload",
        "block_label",
        "break_label",
        "else_clause",
        "switch_case",
        "comment",
        "byte_alignment",
        "address_space",
        "link_section",
        "calling_convention",
    });
}

fn isAny(value: []const u8, candidates: []const []const u8) bool {
    for (candidates) |candidate| {
        if (std.mem.eql(u8, value, candidate)) return true;
    }
    return false;
}

fn field(ts_node: ts.Node, name: []const u8) ?ts.Node {
    return ts_node.childByFieldName(name);
}

fn firstNamed(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        return child;
    }
    return null;
}

fn firstNamedOfKind(ts_node: ts.Node, name: []const u8) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (std.mem.eql(u8, child.kind(), name)) return child;
    }
    return null;
}

fn firstNonHelper(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        if (isHelperKind(child.kind())) continue;
        return child;
    }
    return null;
}

fn firstNonHelperNotEqual(ts_node: ts.Node, skip: ?ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        if (isHelperKind(child.kind())) continue;
        if (skip) |skip_node| {
            if (child.eql(skip_node)) continue;
        }
        return child;
    }
    return null;
}

fn lastNamed(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var result: ?ts.Node = null;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        result = child;
    }
    return result;
}

fn lastNonHelper(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var result: ?ts.Node = null;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        if (isHelperKind(child.kind())) continue;
        result = child;
    }
    return result;
}

fn lastValueChild(ts_node: ts.Node, name_node: ?ts.Node, type_node: ?ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var result: ?ts.Node = null;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        if (isHelperKind(child.kind())) continue;
        if (name_node) |name_ts| {
            if (child.eql(name_ts)) continue;
        }
        if (type_node) |type_ts| {
            if (child.eql(type_ts)) continue;
        }
        result = child;
    }
    return result;
}

fn namedAt(ts_node: ts.Node, index: usize) ?ts.Node {
    const count = ts_node.namedChildCount();
    var seen: usize = 0;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        if (seen == index) return child;
        seen += 1;
    }
    return null;
}

fn hasToken(converter: *Converter, ts_node: ts.Node, needle: []const u8) bool {
    const count = ts_node.childCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.child(i) orelse continue;
        if (std.mem.eql(u8, converter.textOf(child), needle)) return true;
    }
    return false;
}

fn findOperator(
    converter: *Converter,
    ts_node: ts.Node,
    comptime lookup: fn ([]const u8) ?node.Operator,
) ?node.Operator {
    const count = ts_node.childCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.child(i) orelse continue;
        if (child.isNamed()) continue;
        if (lookup(converter.textOf(child))) |operator| return operator;
    }

    i = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.child(i) orelse continue;
        if (!child.isNamed()) continue;
        if (std.mem.indexOf(u8, child.kind(), "operator") == null) continue;
        if (lookup(converter.textOf(child))) |operator| return operator;
    }
    return null;
}

test "zig kind mapping falls through shared tables" {
    try std.testing.expectEqual(node.Kind.identifier, common.kindForName("identifier"));
    try std.testing.expectEqual(node.Kind.stringLiteral, common.kindForName("multiline_string"));
    try std.testing.expectEqual(node.Kind.charLiteral, common.kindForName("character"));
}

test "zig operators map through shared tables" {
    try std.testing.expectEqual(node.Operator.add, common.binaryOperatorForText("+%").?);
    try std.testing.expectEqual(node.Operator.mul, common.binaryOperatorForText("*|").?);
    try std.testing.expectEqual(node.Operator.logical_or, common.binaryOperatorForText("orelse").?);
    try std.testing.expectEqual(node.Operator.add_assign, common.assignmentOperatorForText("+%=").?);
    try std.testing.expectEqual(node.Operator.shl_assign, common.assignmentOperatorForText("<<|=").?);
    try std.testing.expectEqual(node.Operator.negate, common.unaryOperatorForText("-%").?);
}
