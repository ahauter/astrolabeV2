//! C tree-sitter frontend.
//!
//! Lowers a C concrete syntax tree into the language-neutral Bonsai tape. C's
//! nested declarators and bare case bodies need explicit handling; everything
//! else reuses the shared leaf/operator tables in `tree_sitter.zig`.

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
        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            try self.convertInto(child, values);
        }
    }

    fn convertBlock(self: *Converter, ts_node: ts.Node) !BlockValue {
        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertSequence(ts_node, &values);
        return .{ .size = @intCast(values.items.len) };
    }

    fn convertAsBlock(self: *Converter, ts_node: ts.Node) !BlockValue {
        if (common.isSequenceKind(ts_node.kind())) return self.convertBlock(ts_node);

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
        if (values.items.len == 0) return .{ .node = try self.out.appendNone() };

        const id = try self.out.appendNodeWithBlocks(
            .tupleLiteral,
            .{},
            node.none_data,
            &.{@intCast(values.items.len)},
        );
        return .{ .node = id };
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

    fn appendTypeValue(self: *Converter, ts_node: ?ts.Node) !Value {
        const type_node = ts_node orelse {
            return .{ .node = try self.out.appendNone() };
        };

        const kind = type_node.kind();
        if (std.mem.eql(u8, kind, "type_descriptor")) {
            const inner = field(type_node, "type") orelse firstTypeSpecifier(type_node);
            return self.appendTypeValue(inner);
        }
        if (isAny(kind, &.{ "primitive_type", "sized_type_specifier", "type_identifier", "macro_type_specifier" })) {
            const id = try self.out.appendNode(
                .typeIdentifier,
                .{},
                try self.out.internIdentifier(self.textOf(type_node)),
            );
            return .{ .node = id };
        }
        if (isAny(kind, &.{ "struct_specifier", "union_specifier", "enum_specifier" })) {
            const name = field(type_node, "name") orelse firstNamedOfKind(type_node, "type_identifier");
            const text = if (name) |name_node| self.textOf(name_node) else self.textOf(type_node);
            const id = try self.out.appendNode(
                .typeIdentifier,
                .{},
                try self.out.internIdentifier(text),
            );
            return .{ .node = id };
        }

        return self.convertSingle(type_node);
    }

    fn convertTypeInto(self: *Converter, ts_node: ?ts.Node, values: *std.ArrayList(Value)) !void {
        try values.append(self.out.allocator, try self.appendTypeValue(ts_node));
    }

    fn convertInto(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) anyerror!void {
        if (ts_node.isExtra() and !self.options.include_extras) return;

        const previous_span = self.out.current_span;
        self.out.current_span = spanOf(ts_node);
        defer self.out.current_span = previous_span;

        const name = ts_node.kind();

        // ── leaves ───────────────────────────────────────────────────────
        if (isIdentifierKind(name)) {
            return self.appendLeaf(values, .identifier, try self.out.internIdentifier(self.textOf(ts_node)));
        }
        if (isAny(name, &.{ "type_identifier", "primitive_type", "sized_type_specifier", "macro_type_specifier" })) {
            return self.appendLeaf(values, .typeIdentifier, try self.out.internIdentifier(self.textOf(ts_node)));
        }
        if (isAny(name, &.{ "string_literal", "string_content", "system_lib_string", "concatenated_string", "escape_sequence" })) {
            return self.appendLeaf(values, .stringLiteral, try self.out.internStringLiteral(self.textOf(ts_node)));
        }
        if (isAny(name, &.{ "char_literal", "character" })) {
            return self.appendLeaf(values, .charLiteral, try self.out.internStringLiteral(self.textOf(ts_node)));
        }
        if (std.mem.eql(u8, name, "number_literal")) {
            return self.appendLeaf(values, .numberLiteral, try self.out.internNumberLiteral(self.textOf(ts_node)));
        }
        if (std.mem.eql(u8, name, "true") or std.mem.eql(u8, name, "false")) {
            return self.appendLeaf(values, .boolLiteral, @intFromBool(isTrueText(self.textOf(ts_node))));
        }
        if (std.mem.eql(u8, name, "null")) {
            return self.appendLeaf(values, .nullLiteral, node.none_data);
        }
        if (std.mem.eql(u8, name, "comment")) {
            return self.appendLeaf(values, .comment, try self.out.internStringLiteral(self.textOf(ts_node)));
        }
        if (std.mem.eql(u8, name, "preproc_arg") or std.mem.eql(u8, name, "preproc_directive")) {
            return self.appendLeaf(values, .stringLiteral, try self.out.internStringLiteral(self.textOf(ts_node)));
        }

        // ── transparent wrappers ─────────────────────────────────────────
        if (isAny(name, &.{
            "expression_statement",
            "parenthesized_expression",
            "extension_expression",
            "attributed_statement",
            "declaration_list",
            "linkage_specification",
        })) {
            return self.convertSequenceExcluding(ts_node, values, &.{});
        }

        // ── preprocessor ─────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "preproc_include")) {
            return self.convertPreprocInclude(ts_node, values);
        }
        if (std.mem.eql(u8, name, "preproc_def") or std.mem.eql(u8, name, "preproc_function_def")) {
            return self.convertPreprocDef(ts_node, values);
        }
        if (isAny(name, &.{ "preproc_if", "preproc_ifdef", "preproc_elif", "preproc_elifdef", "preproc_else" })) {
            return self.convertPreprocConditional(ts_node, values);
        }
        if (std.mem.eql(u8, name, "preproc_call")) return;

        // ── declarations ─────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "function_definition")) {
            return self.convertFunction(ts_node, values);
        }
        if (std.mem.eql(u8, name, "declaration")) {
            return self.convertDeclaration(ts_node, values);
        }
        if (std.mem.eql(u8, name, "type_definition")) {
            return self.convertTypeDefinition(ts_node, values);
        }
        if (std.mem.eql(u8, name, "parameter_declaration")) {
            return self.convertParameter(ts_node, values);
        }
        if (std.mem.eql(u8, name, "variadic_parameter")) {
            return self.convertVariadicParameter(values);
        }
        if (std.mem.eql(u8, name, "field_declaration")) {
            return self.convertFieldDeclaration(ts_node, values);
        }
        if (std.mem.eql(u8, name, "enumerator")) {
            return self.convertEnumerator(ts_node, values);
        }
        if (std.mem.eql(u8, name, "struct_specifier") or std.mem.eql(u8, name, "union_specifier")) {
            return self.convertStructSpecifier(ts_node, values);
        }
        if (std.mem.eql(u8, name, "enum_specifier")) {
            return self.convertEnumSpecifier(ts_node, values);
        }

        // ── control flow ─────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "if_statement")) {
            return self.convertIf(ts_node, values);
        }
        if (std.mem.eql(u8, name, "while_statement")) {
            return self.convertWhile(ts_node, values);
        }
        if (std.mem.eql(u8, name, "do_statement")) {
            return self.convertDoWhile(ts_node, values);
        }
        if (std.mem.eql(u8, name, "for_statement")) {
            return self.convertFor(ts_node, values);
        }
        if (std.mem.eql(u8, name, "switch_statement")) {
            return self.convertSwitch(ts_node, values);
        }
        if (std.mem.eql(u8, name, "case_statement")) {
            return self.convertCase(ts_node, values);
        }
        if (std.mem.eql(u8, name, "return_statement")) {
            return self.convertReturn(ts_node, values);
        }
        if (std.mem.eql(u8, name, "break_statement")) {
            return self.convertJump(values, .breakStatement);
        }
        if (std.mem.eql(u8, name, "continue_statement")) {
            return self.convertJump(values, .continueStatement);
        }
        if (std.mem.eql(u8, name, "goto_statement")) {
            return self.convertGoto(ts_node, values);
        }
        if (std.mem.eql(u8, name, "labeled_statement")) {
            return self.convertLabeledStatement(ts_node, values);
        }
        if (std.mem.eql(u8, name, "compound_statement")) {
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

        // ── expressions ──────────────────────────────────────────────────
        if (std.mem.eql(u8, name, "binary_expression")) {
            return self.convertBinary(ts_node, values);
        }
        if (std.mem.eql(u8, name, "assignment_expression")) {
            return self.convertAssignment(ts_node, values);
        }
        if (std.mem.eql(u8, name, "unary_expression")) {
            return self.convertUnary(ts_node, values);
        }
        if (std.mem.eql(u8, name, "update_expression")) {
            return self.convertUpdate(ts_node, values);
        }
        if (std.mem.eql(u8, name, "pointer_expression")) {
            return self.convertPointer(ts_node, values);
        }
        if (std.mem.eql(u8, name, "conditional_expression")) {
            return self.convertConditional(ts_node, values);
        }
        if (std.mem.eql(u8, name, "call_expression")) {
            return self.convertCall(ts_node, values);
        }
        if (std.mem.eql(u8, name, "field_expression")) {
            return self.convertMember(ts_node, values);
        }
        if (std.mem.eql(u8, name, "subscript_expression")) {
            return self.convertSubscript(ts_node, values);
        }
        if (std.mem.eql(u8, name, "cast_expression")) {
            return self.convertCast(ts_node, values);
        }
        if (std.mem.eql(u8, name, "sizeof_expression")) {
            return self.convertSizeof(ts_node, values);
        }
        if (std.mem.eql(u8, name, "compound_literal_expression")) {
            return self.convertCompoundLiteral(ts_node, values);
        }
        if (std.mem.eql(u8, name, "initializer_list")) {
            return self.convertInitializerList(ts_node, values);
        }
        if (std.mem.eql(u8, name, "initializer_pair")) {
            return self.convertInitializerPair(ts_node, values);
        }
        if (std.mem.eql(u8, name, "comma_expression")) {
            return self.convertComma(ts_node, values);
        }

        const mapped = common.kindForName(name);
        if (mapped != .unknown and node.shape(mapped).arity == 0) {
            return self.convertMappedLeaf(ts_node, values, mapped);
        }

        return self.convertOpaqueInto(ts_node, values);
    }

    fn convertSequenceExcluding(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        excluded: []const []const u8,
    ) !void {
        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (isAny(child.kind(), excluded)) continue;
            try self.convertInto(child, values);
        }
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
                return self.appendLeaf(values, kind, @intFromBool(isTrueText(self.textOf(ts_node))));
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

    fn convertFunction(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const declarator = field(ts_node, "declarator");
        const function_declarator = if (declarator) |decl| findFunctionDeclarator(decl) else null;

        const name_node = if (function_declarator) |fd|
            declaratorName(field(fd, "declarator") orelse fd)
        else if (declarator) |decl|
            declaratorName(decl)
        else
            null;

        const params_node = if (function_declarator) |fd| field(fd, "parameters") else null;
        const return_node = field(ts_node, "type");
        const body_node = field(ts_node, "body");

        try self.convertOptionalSingle(name_node);

        const params_block = if (params_node) |params_ts|
            try self.convertAsBlock(params_ts)
        else
            BlockValue{ .size = 0 };

        _ = try self.appendTypeValue(return_node);

        const body_block = if (body_node) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const flags: node.Flags = .{
            .is_static = self.hasTokenDeep(ts_node, "static"),
        };
        const id = try self.out.appendNodeWithBlocks(
            .function,
            flags,
            node.none_data,
            &.{ params_block.size, body_block.size },
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertDeclaration(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const type_node = field(ts_node, "type");
        const is_const = self.hasTokenDeep(ts_node, "const");

        var found_declarator = false;
        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            const field_name = ts_node.fieldNameForNamedChild(i);
            if (field_name == null or !std.mem.eql(u8, field_name.?, "declarator")) continue;
            found_declarator = true;

            const name_node: ?ts.Node = if (std.mem.eql(u8, child.kind(), "init_declarator"))
                declaratorName(field(child, "declarator"))
            else
                declaratorName(child);

            try self.convertOptionalSingle(name_node);
            _ = try self.appendTypeValue(type_node);

            if (std.mem.eql(u8, child.kind(), "init_declarator")) {
                try self.convertOptionalSingle(field(child, "value"));
            } else {
                _ = try self.out.appendNone();
            }

            const flags: node.Flags = .{ .is_const = is_const };
            const id = try self.out.appendNode(.variableDeclaration, flags, node.none_data);
            try values.append(self.out.allocator, .{ .node = id });
        }

        if (!found_declarator) {
            if (type_node) |type_ts| {
                if (hasBody(type_ts)) {
                    return self.convertInto(type_ts, values);
                }
            }
        }
    }

    fn convertTypeDefinition(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const type_node = field(ts_node, "type");

        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            const field_name = ts_node.fieldNameForNamedChild(i);
            if (field_name == null or !std.mem.eql(u8, field_name.?, "declarator")) continue;

            try self.convertOptionalSingle(declaratorName(child));
            _ = try self.appendTypeValue(type_node);

            const id = try self.out.appendNode(.typeAlias, .{}, node.none_data);
            try values.append(self.out.allocator, .{ .node = id });
        }
    }

    fn convertParameter(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const name_node = declaratorName(field(ts_node, "declarator"));
        const type_node = field(ts_node, "type");

        try self.convertOptionalSingle(name_node);
        _ = try self.appendTypeValue(type_node);
        _ = try self.out.appendNone();

        const id = try self.out.appendNode(.parameter, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertVariadicParameter(self: *Converter, values: *std.ArrayList(Value)) !void {
        _ = try self.out.appendNone();
        _ = try self.out.appendNone();
        _ = try self.out.appendNone();

        const id = try self.out.appendNode(.parameter, .{ .is_variadic = true }, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertFieldDeclaration(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const type_node = field(ts_node, "type");

        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            const field_name = ts_node.fieldNameForNamedChild(i);
            if (field_name == null or !std.mem.eql(u8, field_name.?, "declarator")) continue;

            try self.convertOptionalSingle(declaratorName(child));
            _ = try self.appendTypeValue(type_node);
            _ = try self.out.appendNone();

            const id = try self.out.appendNode(.variableDeclaration, .{}, node.none_data);
            try values.append(self.out.allocator, .{ .node = id });
        }
    }

    fn convertEnumerator(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(field(ts_node, "name"));
        _ = try self.out.appendNone();
        try self.convertOptionalSingle(field(ts_node, "value"));

        const id = try self.out.appendNode(.variableDeclaration, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertStructSpecifier(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const body_node = field(ts_node, "body");
        if (body_node == null) return self.convertTypeInto(ts_node, values);

        try self.convertOptionalSingle(field(ts_node, "name"));

        var body_values = std.ArrayList(Value).empty;
        defer body_values.deinit(self.out.allocator);
        if (body_node) |body_ts| try self.convertSequence(body_ts, &body_values);

        const id = try self.out.appendNodeWithBlocks(
            .structDeclaration,
            .{},
            node.none_data,
            &.{ 0, @intCast(body_values.items.len) },
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertEnumSpecifier(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const body_node = field(ts_node, "body");
        if (body_node == null) return self.convertTypeInto(ts_node, values);

        try self.convertOptionalSingle(field(ts_node, "name"));

        var body_values = std.ArrayList(Value).empty;
        defer body_values.deinit(self.out.allocator);
        if (body_node) |body_ts| try self.convertSequence(body_ts, &body_values);

        const id = try self.out.appendNodeWithBlocks(
            .enumDeclaration,
            .{},
            node.none_data,
            &.{ 0, @intCast(body_values.items.len) },
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertIf(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const condition = field(ts_node, "condition") orelse firstNonExtraNamed(ts_node) orelse {
            return self.convertOpaqueInto(ts_node, values);
        };
        const consequence = field(ts_node, "consequence") orelse firstNonExtraNotEqual(ts_node, condition);

        _ = try self.convertSingle(condition);
        const then_block = if (consequence) |then_ts|
            try self.convertAsBlock(then_ts)
        else
            BlockValue{ .size = 0 };

        const if_id = try self.out.appendNodeWithBlocks(
            .ifStatement,
            .{},
            node.none_data,
            &.{then_block.size},
        );
        try values.append(self.out.allocator, .{ .node = if_id });

        if (field(ts_node, "alternative")) |else_clause| {
            const alternative = firstNonExtraNamed(else_clause);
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

    fn convertWhile(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const condition = field(ts_node, "condition");
        const body = field(ts_node, "body") orelse firstNonExtraNotEqual(ts_node, condition orelse {
            return self.convertOpaqueInto(ts_node, values);
        });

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
    }

    fn convertDoWhile(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const body = field(ts_node, "body");
        const condition = field(ts_node, "condition");

        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        try self.convertOptionalSingle(condition);

        const id = try self.out.appendNodeWithBlocks(
            .doWhileLoop,
            .{},
            node.none_data,
            &.{body_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertFor(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(field(ts_node, "initializer"));
        try self.convertOptionalSingle(field(ts_node, "condition"));
        try self.convertOptionalSingle(field(ts_node, "update"));

        const body = field(ts_node, "body");
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .forLoop,
            .{},
            node.none_data,
            &.{body_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertSwitch(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(field(ts_node, "condition"));

        const body = field(ts_node, "body");
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .switchStatement,
            .{},
            node.none_data,
            &.{body_block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertCase(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const value_node = field(ts_node, "value");
        if (value_node) |value_ts| {
            _ = try self.convertSingle(value_ts);
        }

        var body_values = std.ArrayList(Value).empty;
        defer body_values.deinit(self.out.allocator);

        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (value_node) |value_ts| {
                if (child.eql(value_ts)) continue;
            }
            try self.convertInto(child, &body_values);
        }

        const id = try self.out.appendNodeWithBlocks(
            if (value_node == null) .defaultCase else .caseStatement,
            .{},
            node.none_data,
            &.{@intCast(body_values.items.len)},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertReturn(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(firstNonExtraNamed(ts_node));
        const id = try self.out.appendNode(.returnStatement, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertJump(self: *Converter, values: *std.ArrayList(Value), kind: node.Kind) !void {
        _ = try self.out.appendNone();
        const id = try self.out.appendNode(kind, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertGoto(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(field(ts_node, "label"));
        const id = try self.out.appendNode(.gotoStatement, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertLabeledStatement(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const label_node = field(ts_node, "label");
        try self.convertOptionalSingle(label_node);

        const statement = firstNonExtraNotEqual(ts_node, label_node orelse {
            return self.convertOpaqueInto(ts_node, values);
        });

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

    fn convertUnary(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const argument = field(ts_node, "argument") orelse firstNonExtraNamed(ts_node);
        if (argument == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        const operator = findOperator(self, ts_node, common.unaryOperatorForText) orelse .other;
        _ = try self.convertSingle(argument.?);

        const id = try self.out.appendNode(.unaryExpression, .{}, @backingInt(operator));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertUpdate(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const argument = field(ts_node, "argument") orelse firstNonExtraNamed(ts_node);
        if (argument == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        const op_text = operatorText(self, ts_node);
        const operator: node.Operator = if (std.mem.eql(u8, op_text, "--")) .dec else .inc;
        _ = try self.convertSingle(argument.?);

        const id = try self.out.appendNode(.unaryExpression, .{}, @backingInt(operator));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertPointer(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const argument = field(ts_node, "argument") orelse firstNonExtraNamed(ts_node);
        if (argument == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        const op_text = operatorText(self, ts_node);
        const operator: node.Operator = if (std.mem.eql(u8, op_text, "&")) .address_of else .deref;
        _ = try self.convertSingle(argument.?);

        const id = try self.out.appendNode(.unaryExpression, .{}, @backingInt(operator));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertConditional(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const condition = field(ts_node, "condition") orelse firstNonExtraNamed(ts_node) orelse {
            return self.convertOpaqueInto(ts_node, values);
        };

        try self.convertOptionalSingle(condition);
        try self.convertOptionalSingle(field(ts_node, "consequence"));
        try self.convertOptionalSingle(field(ts_node, "alternative"));

        const id = try self.out.appendNode(.conditionalExpression, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertCall(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const callee = field(ts_node, "function") orelse firstNonExtraNamed(ts_node) orelse {
            return self.convertOpaqueInto(ts_node, values);
        };
        const arguments = field(ts_node, "arguments");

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

    fn convertMember(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const object = field(ts_node, "argument") orelse firstNonExtraNamed(ts_node);
        const member = field(ts_node, "field") orelse lastNonExtraNamed(ts_node);
        if (object == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        _ = try self.convertSingle(object.?);
        if (member) |member_ts| {
            _ = try self.convertSingle(member_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const id = try self.out.appendNode(.memberAccess, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertSubscript(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const object = field(ts_node, "argument") orelse namedAt(ts_node, 0);
        const index = field(ts_node, "index") orelse namedAt(ts_node, 1);
        if (object == null or index == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        _ = try self.convertSingle(object.?);
        _ = try self.convertSingle(index.?);

        const id = try self.out.appendNode(.indexAccess, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertCast(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const value_node = field(ts_node, "value");
        const type_node = field(ts_node, "type");
        if (value_node == null) {
            return self.convertOpaqueInto(ts_node, values);
        }

        _ = try self.convertSingle(value_node.?);
        _ = try self.appendTypeValue(type_node);

        const id = try self.out.appendNode(.castExpression, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertSizeof(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        if (field(ts_node, "value")) |value_node| {
            _ = try self.convertSingle(value_node);
        } else if (field(ts_node, "type")) |type_node| {
            _ = try self.appendTypeValue(type_node);
        } else {
            _ = try self.out.appendNone();
        }

        const id = try self.out.appendNode(.unaryExpression, .{}, @backingInt(node.Operator.other));
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertCompoundLiteral(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        _ = try self.appendTypeValue(field(ts_node, "type"));

        const body_block = if (field(ts_node, "value")) |body_ts|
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
            .arrayLiteral,
            .{},
            node.none_data,
            &.{@intCast(elements.items.len)},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertInitializerPair(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const designator = field(ts_node, "designator") orelse firstNonExtraNamed(ts_node);
        const value_node = field(ts_node, "value") orelse lastNonExtraNamed(ts_node);

        if (designator) |designator_ts| {
            const kind = designator_ts.kind();
            const inner = if (std.mem.eql(u8, kind, "field_designator") or
                std.mem.eql(u8, kind, "subscript_designator"))
                firstNonExtraNamed(designator_ts) orelse designator_ts
            else
                designator_ts;
            _ = try self.convertSingle(inner);
        } else {
            _ = try self.out.appendNone();
        }

        if (value_node) |value_ts| {
            _ = try self.convertSingle(value_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const id = try self.out.appendNode(.keyValuePair, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertComma(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        var elements = std.ArrayList(Value).empty;
        defer elements.deinit(self.out.allocator);
        try self.convertSequence(ts_node, &elements);

        const id = try self.out.appendNodeWithBlocks(
            .tupleLiteral,
            .{},
            node.none_data,
            &.{@intCast(elements.items.len)},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertPreprocInclude(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        _ = try self.out.appendNone();
        try self.convertOptionalSingle(field(ts_node, "path"));
        const id = try self.out.appendNode(.importDeclaration, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertPreprocDef(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        try self.convertOptionalSingle(field(ts_node, "name"));
        _ = try self.out.appendNone();
        try self.convertOptionalSingle(field(ts_node, "value"));

        const id = try self.out.appendNode(.variableDeclaration, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertPreprocConditional(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (isAny(child.kind(), &.{ "preproc_else", "preproc_elif", "preproc_elifdef" })) continue;
            if (ts_node.fieldNameForNamedChild(i)) |field_name| {
                if (isAny(field_name, &.{ "condition", "name", "alternative" })) continue;
            }
            try self.convertInto(child, values);
        }
    }

    fn hasTokenDeep(self: *Converter, ts_node: ts.Node, text: []const u8) bool {
        const count = ts_node.childCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (!child.isNamed() and std.mem.eql(u8, text, self.textOf(child))) return true;
            if (child.isNamed() and self.hasTokenDeep(child, text)) return true;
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
};

fn isIdentifierKind(name: []const u8) bool {
    return std.mem.eql(u8, name, "identifier") or
        std.mem.eql(u8, name, "field_identifier") or
        std.mem.eql(u8, name, "statement_identifier");
}

fn declaratorName(ts_node: ?ts.Node) ?ts.Node {
    const current = ts_node orelse return null;
    const kind = current.kind();

    if (isIdentifierKind(kind) or std.mem.eql(u8, kind, "type_identifier")) return current;

    if (isAny(kind, &.{
        "function_declarator",
        "pointer_declarator",
        "array_declarator",
        "parenthesized_declarator",
        "attributed_declarator",
        "abstract_pointer_declarator",
        "abstract_function_declarator",
        "abstract_array_declarator",
        "abstract_parenthesized_declarator",
    })) {
        if (field(current, "declarator")) |inner| {
            if (declaratorName(inner)) |found| return found;
        }
    }

    return firstNamedIdentifier(current);
}

fn findFunctionDeclarator(ts_node: ts.Node) ?ts.Node {
    if (std.mem.eql(u8, ts_node.kind(), "function_declarator")) return ts_node;
    if (field(ts_node, "declarator")) |inner| return findFunctionDeclarator(inner);
    return null;
}

fn hasBody(ts_node: ts.Node) bool {
    return field(ts_node, "body") != null;
}

fn isTrueText(text: []const u8) bool {
    return std.mem.eql(u8, text, "true") or std.mem.eql(u8, text, "TRUE");
}

fn findOperator(
    self: *Converter,
    ts_node: ts.Node,
    lookup: *const fn ([]const u8) ?node.Operator,
) ?node.Operator {
    if (field(ts_node, "operator")) |operator_node| {
        if (lookup(self.textOf(operator_node))) |op| return op;
    }

    const count = ts_node.childCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.child(i) orelse continue;
        if (child.isNamed()) continue;
        if (lookup(self.textOf(child))) |op| return op;
    }
    return null;
}

fn operatorText(self: *Converter, ts_node: ts.Node) []const u8 {
    if (field(ts_node, "operator")) |operator_node| return self.textOf(operator_node);

    const count = ts_node.childCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.child(i) orelse continue;
        if (!child.isNamed()) return self.textOf(child);
    }
    return "";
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

fn firstNonExtraNamed(ts_node: ts.Node) ?ts.Node {
    return firstNamed(ts_node);
}

fn firstNonExtraNotEqual(ts_node: ts.Node, other: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        if (child.eql(other)) continue;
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

fn firstTypeSpecifier(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (isAny(child.kind(), &.{
            "primitive_type",
            "sized_type_specifier",
            "type_identifier",
            "struct_specifier",
            "union_specifier",
            "enum_specifier",
            "macro_type_specifier",
            "type_descriptor",
        })) return child;
    }
    return null;
}

fn firstNamedIdentifier(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (isIdentifierKind(child.kind()) or std.mem.eql(u8, child.kind(), "type_identifier")) return child;
        if (firstNamedIdentifier(child)) |found| return found;
    }
    return null;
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

fn lastNonExtraNamed(ts_node: ts.Node) ?ts.Node {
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
