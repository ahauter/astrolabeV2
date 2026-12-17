const std = @import("std");
const ts = @import("tree-sitter");
const node = @import("../ast/node.zig");
const bonsai = @import("../ast/bonsai.zig");
const span = @import("../ast/span.zig");

pub const Bonsai = bonsai.Bonsai;
pub const ConvertError = bonsai.Bonsai.Error || error{UnexpectedValueCount};

pub const Value = union(enum) {
    node: node.Id,
    block: BlockValue,
};

pub const BlockValue = struct {
    size: node.BlockSize,
};

pub const Options = struct {
    include_extras: bool = false,
    track_spans: bool = false,
};

const kind_map = std.StaticStringMap(node.Kind).initComptime(.{
    .{ "source_file", .root },
    .{ "program", .root },
    .{ "module", .root },
    .{ "translation_unit", .root },

    .{ "function_definition", .function },
    .{ "function_declaration", .function },
    .{ "function_item", .function },
    .{ "method_definition", .function },
    .{ "method_declaration", .function },
    .{ "func_literal", .function },
    .{ "method_elem", .function },
    .{ "constructor_declaration", .function },
    .{ "generator_function_declaration", .function },
    .{ "generator_function", .function },
    .{ "arrow_function", .lambda },
    .{ "lambda_expression", .lambda },
    .{ "closure_expression", .lambda },

    .{ "parameter", .parameter },
    .{ "formal_parameter", .parameter },
    .{ "parameter_declaration", .parameter },
    .{ "variadic_parameter_declaration", .parameter },
    .{ "type_parameter_declaration", .parameter },
    .{ "required_parameter", .parameter },
    .{ "optional_parameter", .parameter },
    .{ "variadic_parameter", .parameter },
    .{ "self_parameter", .parameter },
    .{ "receiver", .parameter },

    .{ "variable_declarator", .variableDeclaration },
    .{ "var_spec", .variableDeclaration },
    .{ "const_spec", .variableDeclaration },
    .{ "let_declaration", .variableDeclaration },
    .{ "variable_declaration", .variableDeclaration },

    .{ "assignment_expression", .assignment },
    .{ "assignment", .assignment },
    .{ "assignment_statement", .assignment },
    .{ "augmented_assignment_expression", .assignment },
    .{ "augmented_assignment", .assignment },
    .{ "compound_assignment_expr", .assignment },

    .{ "inc_statement", .unaryExpression },
    .{ "dec_statement", .unaryExpression },
    .{ "short_var_declaration", .variableDeclaration },

    .{ "binary_expression", .binaryExpression },
    .{ "comparison_expression", .binaryExpression },
    .{ "comparison_operator", .binaryExpression },
    .{ "boolean_operator", .binaryExpression },
    .{ "arithmetic_expression", .binaryExpression },

    .{ "unary_expression", .unaryExpression },
    .{ "not_operator", .unaryExpression },
    .{ "unary_operator", .unaryExpression },

    .{ "conditional_expression", .conditionalExpression },
    .{ "ternary_expression", .conditionalExpression },

    .{ "call_expression", .call },
    .{ "call", .call },
    .{ "function_call", .call },
    .{ "method_invocation", .call },
    .{ "invocation_expression", .call },
    .{ "macro_invocation", .call },

    .{ "selector_expression", .memberAccess },
    .{ "field_expression", .memberAccess },
    .{ "member_expression", .memberAccess },
    .{ "member_access_expression", .memberAccess },
    .{ "navigation_expression", .memberAccess },
    .{ "attribute", .memberAccess },
    .{ "qualified_type", .memberAccess },

    .{ "index_expression", .indexAccess },
    .{ "subscript_expression", .indexAccess },
    .{ "element_access_expression", .indexAccess },
    .{ "index_access", .indexAccess },

    .{ "slice_expression", .slice },
    .{ "slice", .slice },

    .{ "if_statement", .ifStatement },
    .{ "if_expression", .ifStatement },
    .{ "else_clause", .elseStatement },
    .{ "else_statement", .elseStatement },

    .{ "while_statement", .whileLoop },
    .{ "while_expression", .whileLoop },
    .{ "do_statement", .doWhileLoop },
    .{ "do_while_statement", .doWhileLoop },
    .{ "for_statement", .forLoop },
    .{ "for_expression", .forLoop },
    .{ "for_in_statement", .forEachLoop },
    .{ "for_of_statement", .forEachLoop },
    .{ "for_range_loop", .forEachLoop },
    .{ "range_clause", .forEachLoop },
    .{ "loop_expression", .loop },
    .{ "loop_statement", .loop },

    .{ "switch_statement", .switchStatement },
    .{ "switch_expression", .switchStatement },
    .{ "expression_switch_statement", .switchStatement },
    .{ "type_switch_statement", .switchStatement },
    .{ "match_expression", .switchStatement },
    .{ "match_statement", .switchStatement },
    .{ "select_statement", .switchStatement },
    .{ "case_statement", .caseStatement },
    .{ "case_clause", .caseStatement },
    .{ "switch_case", .caseStatement },
    .{ "match_arm", .caseStatement },
    .{ "expression_case", .caseStatement },
    .{ "type_case", .caseStatement },
    .{ "communication_case", .caseStatement },
    .{ "default_case", .defaultCase },
    .{ "default", .defaultCase },
    .{ "fallthrough_statement", .fallthroughStatement },

    .{ "return_statement", .returnStatement },
    .{ "return_expression", .returnStatement },
    .{ "break_statement", .breakStatement },
    .{ "break_expression", .breakStatement },
    .{ "continue_statement", .continueStatement },
    .{ "continue_expression", .continueStatement },
    .{ "throw_statement", .throwStatement },
    .{ "raise_statement", .throwStatement },
    .{ "yield_statement", .yieldStatement },
    .{ "yield_expression", .yieldStatement },
    .{ "defer_statement", .deferStatement },
    .{ "goto_statement", .gotoStatement },
    .{ "labeled_statement", .labeledStatement },
    .{ "go_statement", .goStatement },
    .{ "send_statement", .sendStatement },
    .{ "receive_statement", .receiveStatement },
    .{ "label_statement", .label },
    .{ "label", .label },
    .{ "block_label", .label },
    .{ "break_label", .label },

    .{ "try_statement", .tryStatement },
    .{ "try_expression", .tryStatement },
    .{ "catch_clause", .catchClause },
    .{ "except_clause", .catchClause },

    .{ "import_statement", .importDeclaration },
    .{ "import_declaration", .importDeclaration },
    .{ "import_spec", .importDeclaration },
    .{ "import", .importDeclaration },
    .{ "use_declaration", .importDeclaration },
    .{ "use", .importDeclaration },

    .{ "type_alias", .typeAlias },
    .{ "type_alias_declaration", .typeAlias },
    .{ "type_definition", .typeAlias },
    .{ "type_declaration", .typeAlias },
    .{ "type_spec", .typeAlias },

    .{ "class_definition", .classDeclaration },
    .{ "class_declaration", .classDeclaration },
    .{ "class", .classDeclaration },
    .{ "pointer_type", .pointerType },
    .{ "array_type", .arrayType },
    .{ "implicit_length_array_type", .arrayType },
    .{ "slice_type", .sliceType },
    .{ "map_type", .mapType },
    .{ "channel_type", .channelType },
    .{ "function_type", .functionType },
    .{ "generic_type", .genericType },
    .{ "type_instantiation_expression", .typeInstantiation },
    .{ "struct_item", .structDeclaration },
    .{ "struct_specifier", .structDeclaration },
    .{ "struct_definition", .structDeclaration },
    .{ "struct_type", .structDeclaration },
    .{ "struct_declaration", .structDeclaration },
    .{ "union_declaration", .structDeclaration },
    .{ "opaque_declaration", .structDeclaration },
    .{ "anonymous_struct_initializer", .structDeclaration },
    .{ "enum_item", .enumDeclaration },
    .{ "enum_declaration", .enumDeclaration },
    .{ "enum_specifier", .enumDeclaration },
    .{ "interface_declaration", .interfaceDeclaration },
    .{ "interface_type", .interfaceDeclaration },
    .{ "trait_item", .traitDeclaration },
    .{ "trait_definition", .traitDeclaration },

    .{ "block", .blockStatement },
    .{ "statement_block", .blockStatement },
    .{ "compound_statement", .blockStatement },
    .{ "block_expression", .blockExpression },

    .{ "identifier", .identifier },
    .{ "blank_identifier", .identifier },
    .{ "dot", .identifier },
    .{ "field_identifier", .identifier },
    .{ "property_identifier", .identifier },
    .{ "shorthand_property_identifier", .identifier },
    .{ "shorthand_property_identifier_pattern", .identifier },
    .{ "namespace_identifier", .identifier },
    .{ "package_identifier", .identifier },
    .{ "self", .identifier },
    .{ "this", .identifier },
    .{ "super", .identifier },
    .{ "label_name", .identifier },

    .{ "type_identifier", .typeIdentifier },
    .{ "primitive_type", .typeIdentifier },
    .{ "type_parameter", .typeIdentifier },

    .{ "string", .stringLiteral },
    .{ "string_literal", .stringLiteral },
    .{ "raw_string_literal", .stringLiteral },
    .{ "interpreted_string_literal", .stringLiteral },
    .{ "interpreted_string_literal_content", .stringLiteral },
    .{ "raw_string_literal_content", .stringLiteral },
    .{ "template_string", .stringLiteral },
    .{ "string_content", .stringLiteral },
    .{ "char_literal", .charLiteral },
    .{ "character_literal", .charLiteral },
    .{ "character", .charLiteral },
    .{ "character_content", .charLiteral },
    .{ "rune_literal", .charLiteral },

    .{ "number", .numberLiteral },
    .{ "integer", .numberLiteral },
    .{ "integer_literal", .numberLiteral },
    .{ "int_literal", .numberLiteral },
    .{ "float", .numberLiteral },
    .{ "float_literal", .numberLiteral },
    .{ "decimal_integer_literal", .numberLiteral },
    .{ "hex_integer_literal", .numberLiteral },
    .{ "octal_integer_literal", .numberLiteral },
    .{ "binary_integer_literal", .numberLiteral },
    .{ "imaginary_literal", .numberLiteral },

    .{ "true", .boolLiteral },
    .{ "false", .boolLiteral },
    .{ "boolean_literal", .boolLiteral },
    .{ "boolean", .boolLiteral },
    .{ "null", .nullLiteral },
    .{ "nil", .nullLiteral },
    .{ "none", .nullLiteral },
    .{ "null_literal", .nullLiteral },
    .{ "undefined", .nullLiteral },
    .{ "iota", .iota },
    .{ "comment", .comment },

    .{ "await_expression", .awaitExpression },
    .{ "await", .awaitExpression },
    .{ "cast_expression", .castExpression },
    .{ "type_cast_expression", .castExpression },
    .{ "type_assertion_expression", .castExpression },
    .{ "type_conversion_expression", .castExpression },
    .{ "new_expression", .newExpression },
    .{ "object_creation_expression", .newExpression },

    .{ "array", .arrayLiteral },
    .{ "array_literal", .arrayLiteral },
    .{ "array_expression", .arrayLiteral },
    .{ "list", .arrayLiteral },
    .{ "list_literal", .arrayLiteral },
    .{ "tuple", .tupleLiteral },
    .{ "set", .setLiteral },
    .{ "map", .mapLiteral },
    .{ "dictionary", .mapLiteral },
    .{ "object", .mapLiteral },
    .{ "struct_expression", .mapLiteral },
    .{ "composite_literal", .compositeLiteral },
    .{ "key_value_pair", .keyValuePair },
    .{ "pair", .keyValuePair },
    .{ "field_initializer", .keyValuePair },
    .{ "property", .keyValuePair },
    .{ "spread_element", .spread },
    .{ "rest_pattern", .spread },
    .{ "splat", .spread },
    .{ "variadic_argument", .spread },
    .{ "range_expression", .rangeExpression },
});

const binary_ops = std.StaticStringMap(node.Operator).initComptime(.{
    .{ "+", .add },
    .{ "-", .sub },
    .{ "*", .mul },
    .{ "/", .div },
    .{ "%", .mod },
    .{ "**", .pow },
    .{ "+%", .add },
    .{ "-%", .sub },
    .{ "*%", .mul },
    .{ "+|", .add },
    .{ "-|", .sub },
    .{ "*|", .mul },
    .{ "<<|", .shl },
    .{ ">>|", .shr },
    .{ "orelse", .logical_or },
    .{ "==", .eq },
    .{ "===", .eq },
    .{ "!=", .ne },
    .{ "!==", .ne },
    .{ "<", .lt },
    .{ "<=", .le },
    .{ ">", .gt },
    .{ ">=", .ge },
    .{ "&&", .logical_and },
    .{ "and", .logical_and },
    .{ "||", .logical_or },
    .{ "or", .logical_or },
    .{ "&", .bit_and },
    .{ "|", .bit_or },
    .{ "^", .bit_xor },
    .{ "&^", .bit_clear },
    .{ "<<", .shl },
    .{ ">>", .shr },
    .{ "in", .in },
    .{ "not in", .not_in },
    .{ "is", .is },
    .{ "is not", .is_not },
    .{ "??", .logical_or },
});

const assignment_ops = std.StaticStringMap(node.Operator).initComptime(.{
    .{ "=", .assign },
    .{ ":=", .assign },
    .{ "+=", .add_assign },
    .{ "-=", .sub_assign },
    .{ "*=", .mul_assign },
    .{ "/=", .div_assign },
    .{ "%=", .mod_assign },
    .{ "**=", .pow_assign },
    .{ "*%=", .mul_assign },
    .{ "*|=", .mul_assign },
    .{ "+%=", .add_assign },
    .{ "+|=", .add_assign },
    .{ "-%=", .sub_assign },
    .{ "-|=", .sub_assign },
    .{ "<<|=", .shl_assign },
    .{ "&=", .and_assign },
    .{ "|=", .or_assign },
    .{ "^=", .xor_assign },
    .{ "<<=", .shl_assign },
    .{ ">>=", .shr_assign },
    .{ "||=", .or_assign },
    .{ "&&=", .and_assign },
    .{ "??=", .or_assign },
});

const unary_ops = std.StaticStringMap(node.Operator).initComptime(.{
    .{ "-", .negate },
    .{ "-%", .negate },
    .{ "+", .positive },
    .{ "!", .logical_not },
    .{ "not", .logical_not },
    .{ "~", .bit_not },
    .{ "^", .bit_not },
    .{ "&", .address_of },
    .{ "*", .deref },
    .{ "<-", .receive },
    .{ "++", .inc },
    .{ "--", .dec },
    .{ "...", .spread },
});

const sequence_kinds = std.StaticStringMap(void).initComptime(.{
    .{"block"},
    .{"statement_block"},
    .{"compound_statement"},
    .{"block_expression"},
    .{"statement_list"},
    .{"declaration_list"},
    .{"field_declaration_list"},
    .{"enum_variant_list"},
    .{"class_body"},
    .{"interface_body"},
    .{"trait_body"},
    .{"impl_body"},
    .{"switch_body"},
    .{"match_block"},
    .{"match_body"},
    .{"case_body"},
    .{"catch_body"},
    .{"finally_body"},
    .{"try_body"},
    .{"loop_body"},
    .{"parameters"},
    .{"parameter_list"},
    .{"formal_parameters"},
    .{"arguments"},
    .{"argument_list"},
    .{"type_parameters"},
    .{"type_arguments"},
    .{"import_spec_list"},
    .{"var_spec_list"},
    .{"type_parameter_list"},
    .{"literal_value"},
});

pub fn kindForName(name: []const u8) node.Kind {
    if (kind_map.get(name)) |kind| return kind;

    if (std.mem.indexOf(u8, name, "type") != null and
        std.mem.indexOf(u8, name, "identifier") != null) return .typeIdentifier;
    if (std.mem.indexOf(u8, name, "identifier") != null) return .identifier;
    if (std.mem.indexOf(u8, name, "string") != null) return .stringLiteral;
    if (std.mem.indexOf(u8, name, "char") != null) return .charLiteral;
    if (std.mem.indexOf(u8, name, "number") != null or
        std.mem.indexOf(u8, name, "integer") != null or
        std.mem.indexOf(u8, name, "float") != null) return .numberLiteral;
    if (std.mem.indexOf(u8, name, "bool") != null) return .boolLiteral;
    if (std.mem.indexOf(u8, name, "call") != null or
        std.mem.indexOf(u8, name, "invocation") != null) return .call;
    if (std.mem.indexOf(u8, name, "binary") != null or
        std.mem.indexOf(u8, name, "comparison") != null) return .binaryExpression;
    if (std.mem.indexOf(u8, name, "unary") != null) return .unaryExpression;
    if (std.mem.indexOf(u8, name, "assignment") != null) return .assignment;
    if (std.mem.indexOf(u8, name, "if") != null) return .ifStatement;
    if (std.mem.indexOf(u8, name, "else") != null) return .elseStatement;
    if (std.mem.indexOf(u8, name, "while") != null) return .whileLoop;
    if (std.mem.indexOf(u8, name, "for") != null) return .forLoop;
    if (std.mem.indexOf(u8, name, "return") != null) return .returnStatement;
    if (std.mem.indexOf(u8, name, "break") != null) return .breakStatement;
    if (std.mem.indexOf(u8, name, "continue") != null) return .continueStatement;
    if (std.mem.indexOf(u8, name, "class") != null) return .classDeclaration;
    if (std.mem.indexOf(u8, name, "struct") != null) return .structDeclaration;
    if (std.mem.indexOf(u8, name, "enum") != null) return .enumDeclaration;
    if (std.mem.indexOf(u8, name, "interface") != null) return .interfaceDeclaration;
    if (std.mem.indexOf(u8, name, "trait") != null) return .traitDeclaration;
    if (std.mem.indexOf(u8, name, "block") != null) return .blockStatement;
    return .unknown;
}

pub fn isSequenceKind(name: []const u8) bool {
    return sequence_kinds.has(name);
}

pub fn binaryOperatorForText(text: []const u8) ?node.Operator {
    return binary_ops.get(text);
}

pub fn assignmentOperatorForText(text: []const u8) ?node.Operator {
    return assignment_ops.get(text);
}

pub fn unaryOperatorForText(text: []const u8) ?node.Operator {
    return unary_ops.get(text);
}

pub fn fromTree(
    allocator: std.mem.Allocator,
    tree: *const ts.Tree,
    source: []const u8,
    options: Options,
) !Bonsai {
    var result = Bonsai.init();
    errdefer result.deinit(allocator);
    if (options.track_spans) try result.enableSpanTape(allocator, source);

    var converter = Converter{
        .out = &result,
        .source = source,
        .options = options,
    };

    _ = try converter.convertRoot(allocator, tree.rootNode());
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

    fn convertRoot(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node) !node.Id {
        const previous_span = self.out.current_span;
        self.out.current_span = spanOf(ts_node);
        defer self.out.current_span = previous_span;

        var values = std.ArrayList(Value).empty;
        defer values.deinit(allocator);

        try self.convertSequence(allocator, ts_node, &values);

        const size: node.BlockSize = @intCast(values.items.len);
        return self.out.appendNodeWithBlocks(allocator, .root, .{}, node.none_data, &.{size});
    }

    fn convertSequence(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            try self.convertInto(allocator, child, values);
        }
    }

    fn convertBlock(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node) !BlockValue {
        var values = std.ArrayList(Value).empty;
        defer values.deinit(allocator);

        try self.convertSequence(allocator, ts_node, &values);
        return .{ .size = @intCast(values.items.len) };
    }

    fn convertAsBlock(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node) !BlockValue {
        if (isSequenceKind(ts_node.kind())) return self.convertBlock(allocator, ts_node);

        var values = std.ArrayList(Value).empty;
        defer values.deinit(allocator);

        try self.convertInto(allocator, ts_node, &values);
        return .{ .size = @intCast(values.items.len) };
    }

    fn convertSingle(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node) ConvertError!Value {
        if (isMultiValueKind(ts_node.kind())) return self.convertOpaque(allocator, ts_node);
        if (std.mem.eql(u8, ts_node.kind(), "expression_list")) {
            return self.convertExpressionList(allocator, ts_node);
        }

        var values = std.ArrayList(Value).empty;
        defer values.deinit(allocator);

        try self.convertInto(allocator, ts_node, &values);
        if (values.items.len != 1) return error.UnexpectedValueCount;
        return values.items[0];
    }

    fn convertExpressionList(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node) ConvertError!Value {
        if (namedNonExtraCount(ts_node) == 1) {
            const child = namedAt(ts_node, 0) orelse return error.UnexpectedValueCount;
            return self.convertSingle(allocator, child);
        }

        var values = std.ArrayList(Value).empty;
        defer values.deinit(allocator);

        try self.convertSequence(allocator, ts_node, &values);
        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .tupleLiteral,
            .{},
            node.none_data,
            &.{@intCast(values.items.len)},
        );
        return .{ .node = id };
    }

    fn convertOpaque(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node) !Value {
        var values = std.ArrayList(Value).empty;
        defer values.deinit(allocator);

        try self.convertSequence(allocator, ts_node, &values);

        const data = try self.out.internOpaqueKind(allocator, ts_node.kind());
        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .unknown,
            .{},
            data,
            &.{@intCast(values.items.len)},
        );
        return .{ .node = id };
    }

    fn convertOpaqueInto(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const value = try self.convertOpaque(allocator, ts_node);
        try values.append(allocator, value);
    }

    fn appendLeaf(
        self: *Converter,
        allocator: std.mem.Allocator,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        data: u32,
    ) !void {
        const id = try self.out.appendNode(allocator, kind, .{}, data);
        try values.append(allocator, .{ .node = id });
    }

    fn convertInto(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) ConvertError!void {
        if (ts_node.isExtra() and !self.options.include_extras) return;

        const previous_span = self.out.current_span;
        self.out.current_span = spanOf(ts_node);
        defer self.out.current_span = previous_span;

        const name = ts_node.kind();

        if (isAny(name, &.{ "package_clause", "empty_statement" })) return;

        if (isAny(name, &.{
            "expression_statement",
            "parenthesized_expression",
            "parenthesized",
            "grouped_expression",
            "parenthesized_type",
            "literal_element",
            "type_elem",
            "type_constraint",
        })) {
            const child = firstNamed(ts_node) orelse return;
            return self.convertInto(allocator, child, values);
        }

        if (isAny(name, &.{
            "identifier",
            "field_identifier",
            "property_identifier",
            "shorthand_property_identifier",
            "shorthand_property_identifier_pattern",
            "namespace_identifier",
            "package_identifier",
            "self",
            "this",
            "super",
            "label_name",
        })) {
            return self.appendLeaf(
                allocator,
                values,
                .identifier,
                try self.out.internIdentifier(allocator, self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{ "type_identifier", "primitive_type", "type_parameter" })) {
            return self.appendLeaf(
                allocator,
                values,
                .typeIdentifier,
                try self.out.internIdentifier(allocator, self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{
            "string",
            "string_literal",
            "raw_string_literal",
            "interpreted_string_literal",
            "template_string",
            "string_content",
        })) {
            return self.appendLeaf(
                allocator,
                values,
                .stringLiteral,
                try self.out.internStringLiteral(allocator, self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{ "char_literal", "character_literal", "rune_literal" })) {
            return self.appendLeaf(
                allocator,
                values,
                .charLiteral,
                try self.out.internStringLiteral(allocator, self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{
            "number",
            "integer",
            "integer_literal",
            "float",
            "float_literal",
            "decimal_integer_literal",
            "hex_integer_literal",
            "octal_integer_literal",
            "binary_integer_literal",
            "imaginary_literal",
        })) {
            return self.appendLeaf(
                allocator,
                values,
                .numberLiteral,
                try self.out.internNumberLiteral(allocator, self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{ "true", "boolean_literal" })) {
            const text = self.textOf(ts_node);
            const truth = std.mem.eql(u8, text, "true");
            return self.appendLeaf(allocator, values, .boolLiteral, @intFromBool(truth));
        }

        if (std.mem.eql(u8, name, "false")) {
            return self.appendLeaf(allocator, values, .boolLiteral, 0);
        }

        if (isAny(name, &.{ "null", "nil", "none", "null_literal", "undefined" })) {
            return self.appendLeaf(allocator, values, .nullLiteral, node.none_data);
        }

        if (std.mem.eql(u8, name, "iota")) {
            return self.appendLeaf(allocator, values, .iota, node.none_data);
        }

        if (std.mem.eql(u8, name, "comment")) {
            return self.appendLeaf(
                allocator,
                values,
                .comment,
                try self.out.internStringLiteral(allocator, self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{
            "parameter_declaration",
            "variadic_parameter_declaration",
            "type_parameter_declaration",
        })) {
            if (try self.convertParameter(allocator, ts_node, values, name)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (std.mem.eql(u8, name, "field_declaration")) {
            if (try self.convertFieldDeclaration(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "const_declaration", "var_declaration", "type_declaration" })) {
            return self.convertDeclarationGroup(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "inc_statement", "dec_statement" })) {
            if (try self.convertIncDec(allocator, ts_node, values, name)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (std.mem.eql(u8, name, "negated_type")) {
            if (try self.convertNegatedType(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isSequenceKind(name)) {
            return self.convertStandaloneBlock(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "binary_expression",
            "comparison_expression",
            "comparison_operator",
            "boolean_operator",
            "arithmetic_expression",
        })) {
            if (try self.convertBinary(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "unary_expression", "not_operator", "unary_operator" })) {
            if (try self.convertUnary(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "assignment_expression",
            "assignment",
            "assignment_statement",
            "augmented_assignment_expression",
            "augmented_assignment",
            "compound_assignment_expr",
        })) {
            if (try self.convertAssignment(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "call_expression",
            "call",
            "function_call",
            "method_invocation",
            "invocation_expression",
            "macro_invocation",
        })) {
            if (try self.convertCall(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "function_definition",
            "function_declaration",
            "function_item",
            "method_definition",
            "method_declaration",
            "method_elem",
            "func_literal",
            "constructor_declaration",
            "generator_function_declaration",
            "generator_function",
            "arrow_function",
            "lambda_expression",
            "closure_expression",
        })) {
            if (try self.convertFunction(allocator, ts_node, values, name)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "if_statement", "if_expression" })) {
            if (try self.convertIf(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "while_statement", "while_expression" })) {
            if (try self.convertWhile(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "do_statement", "do_while_statement" })) {
            if (try self.convertDoWhile(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "for_statement", "for_expression", "for_in_statement", "for_of_statement", "for_range_loop" })) {
            if (try self.convertFor(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "loop_expression", "loop_statement" })) {
            if (try self.convertLoop(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "return_statement", "return_expression" })) {
            return self.convertOptionalChild(allocator, values, .returnStatement, ts_node, "value");
        }

        if (isAny(name, &.{ "throw_statement", "raise_statement" })) {
            return self.convertOptionalChild(allocator, values, .throwStatement, ts_node, "value");
        }

        if (isAny(name, &.{ "yield_statement", "yield_expression" })) {
            return self.convertOptionalChild(allocator, values, .yieldStatement, ts_node, "value");
        }

        if (std.mem.eql(u8, name, "defer_statement")) {
            return self.convertOptionalChild(allocator, values, .deferStatement, ts_node, "body");
        }

        if (isAny(name, &.{ "break_statement", "break_expression", "continue_statement", "continue_expression" })) {
            const kind: node.Kind = if (std.mem.indexOf(u8, name, "break") != null)
                .breakStatement
            else
                .continueStatement;
            return self.convertOptionalChild(allocator, values, kind, ts_node, "label");
        }

        if (isAny(name, &.{
            "switch_statement",
            "switch_expression",
            "expression_switch_statement",
            "type_switch_statement",
            "match_expression",
            "match_statement",
            "select_statement",
        })) {
            if (try self.convertSwitch(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "case_statement",
            "case_clause",
            "switch_case",
            "match_arm",
            "expression_case",
            "type_case",
            "communication_case",
        })) {
            if (try self.convertCase(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "default_case", "default" })) {
            if (try self.convertDefaultCase(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (std.mem.eql(u8, name, "fallthrough_statement")) {
            return self.appendLeaf(allocator, values, .fallthroughStatement, node.none_data);
        }

        if (isAny(name, &.{ "try_statement", "try_expression" })) {
            if (try self.convertTry(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "catch_clause", "except_clause" })) {
            if (try self.convertCatchClause(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "class_definition",
            "class_declaration",
            "class",
            "struct_item",
            "struct_specifier",
            "struct_definition",
            "struct_type",
            "enum_item",
            "enum_declaration",
            "enum_specifier",
            "interface_declaration",
            "interface_type",
            "trait_item",
            "trait_definition",
        })) {
            if (try self.convertTypeDeclaration(allocator, ts_node, values, name)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "variable_declarator",
            "var_spec",
            "const_spec",
            "short_var_declaration",
            "let_declaration",
        })) {
            if (try self.convertVariableDeclaration(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "import_statement", "import_declaration", "import_spec", "import", "use_declaration", "use" })) {
            if (try self.convertImport(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "type_alias", "type_alias_declaration", "type_definition", "type_spec" })) {
            if (try self.convertTypeAlias(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "array",
            "array_literal",
            "array_expression",
            "list",
            "list_literal",
            "tuple",
            "set",
            "map",
            "dictionary",
            "object",
            "struct_expression",
        })) {
            return self.convertContainer(allocator, ts_node, values, name);
        }

        if (isAny(name, &.{
            "key_value_pair",
            "pair",
            "field_initializer",
            "property",
            "keyed_element",
        })) {
            if (try self.convertKeyValue(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (std.mem.eql(u8, name, "composite_literal")) {
            if (try self.convertCompositeLiteral(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "pointer_type",
            "array_type",
            "implicit_length_array_type",
            "slice_type",
            "map_type",
            "channel_type",
            "function_type",
            "generic_type",
            "type_instantiation_expression",
        })) {
            if (try self.convertTypeExpression(allocator, ts_node, values, name)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "spread_element", "rest_pattern", "splat", "variadic_argument" })) {
            return self.convertUnaryLike(allocator, values, .spread, ts_node);
        }

        if (std.mem.eql(u8, name, "range_expression")) {
            if (try self.convertBinaryLike(allocator, values, .rangeExpression, ts_node, null)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "selector_expression",
            "field_expression",
            "member_expression",
            "member_access_expression",
            "navigation_expression",
            "attribute",
            "qualified_type",
        })) {
            if (try self.convertMemberAccess(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "index_expression", "subscript_expression", "element_access_expression", "index_access" })) {
            if (try self.convertBinaryLike(allocator, values, .indexAccess, ts_node, null)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "slice_expression", "slice" })) {
            if (try self.convertSlice(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (std.mem.eql(u8, name, "conditional_expression") or std.mem.eql(u8, name, "ternary_expression")) {
            if (try self.convertConditional(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (std.mem.eql(u8, name, "await_expression") or std.mem.eql(u8, name, "await")) {
            return self.convertUnaryLike(allocator, values, .awaitExpression, ts_node);
        }

        if (isAny(name, &.{
            "cast_expression",
            "type_cast_expression",
            "type_assertion_expression",
            "type_conversion_expression",
        })) {
            if (try self.convertBinaryLike(allocator, values, .castExpression, ts_node, null)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{ "new_expression", "object_creation_expression" })) {
            if (try self.convertNew(allocator, ts_node, values)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{
            "go_statement",
            "send_statement",
            "receive_statement",
            "labeled_statement",
        })) {
            if (try self.convertGoStatement(allocator, ts_node, values, name)) return;
            return self.convertOpaqueInto(allocator, ts_node, values);
        }

        if (isAny(name, &.{"goto_statement"})) {
            return self.convertOptionalChild(allocator, values, .gotoStatement, ts_node, "label");
        }

        if (std.mem.eql(u8, name, "label")) {
            return self.convertOptionalChild(allocator, values, .label, ts_node, "label");
        }

        const mapped = kindForName(name);
        if (mapped != .unknown and node.shape(mapped).arity == 0) {
            return self.convertMappedLeaf(allocator, ts_node, values, mapped);
        }

        return self.convertOpaqueInto(allocator, ts_node, values);
    }

    fn convertStandaloneBlock(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const block = try self.convertBlock(allocator, ts_node);
        const kind: node.Kind = if (std.mem.eql(u8, ts_node.kind(), "block_expression"))
            .blockExpression
        else
            .blockStatement;
        const id = try self.out.appendNodeWithBlocks(
            allocator,
            kind,
            .{},
            node.none_data,
            &.{block.size},
        );
        try values.append(allocator, .{ .node = id });
    }

    fn convertMappedLeaf(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        kind: node.Kind,
    ) !void {
        switch (kind) {
            .identifier, .typeIdentifier => {
                return self.appendLeaf(allocator, values, kind, try self.out.internIdentifier(allocator, self.textOf(ts_node)));
            },
            .stringLiteral, .charLiteral => {
                return self.appendLeaf(allocator, values, kind, try self.out.internStringLiteral(allocator, self.textOf(ts_node)));
            },
            .numberLiteral => {
                return self.appendLeaf(allocator, values, kind, try self.out.internNumberLiteral(allocator, self.textOf(ts_node)));
            },
            .boolLiteral => {
                const truth = std.mem.eql(u8, self.textOf(ts_node), "true");
                return self.appendLeaf(allocator, values, kind, @intFromBool(truth));
            },
            .nullLiteral, .iota => {
                return self.appendLeaf(allocator, values, kind, node.none_data);
            },
            .comment => {
                return self.appendLeaf(allocator, values, kind, try self.out.internStringLiteral(allocator, self.textOf(ts_node)));
            },
            else => return self.convertOpaqueInto(allocator, ts_node, values),
        }
    }

    fn convertParameter(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        const name_node = field(ts_node, "name") orelse firstNamedIdentifier(ts_node);
        const type_node = field(ts_node, "type") orelse
            field(ts_node, "type_constraint");

        if (name_node) |name_ts| {
            _ = try self.convertSingle(allocator, name_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        if (type_node) |type_ts| {
            _ = try self.convertSingle(allocator, type_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        _ = try self.out.appendNone(allocator);

        const flags: node.Flags = .{
            .is_variadic = std.mem.eql(u8, ts_kind, "variadic_parameter_declaration"),
        };
        const id = try self.out.appendNode(allocator, .parameter, flags, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertFieldDeclaration(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const name_node = field(ts_node, "name");
        const type_node = field(ts_node, "type");
        const tag_node = field(ts_node, "tag");

        try self.convertOptionalSingle(allocator, name_node);
        try self.convertOptionalSingle(allocator, type_node);
        try self.convertOptionalSingle(allocator, tag_node);

        const id = try self.out.appendNode(allocator, .variableDeclaration, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertDeclarationGroup(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !void {
        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (child.isExtra()) continue;
            if (isAny(child.kind(), &.{ "var_spec_list", "import_spec_list" })) {
                try self.convertSequence(allocator, child, values);
            } else {
                try self.convertInto(allocator, child, values);
            }
        }
    }

    fn convertIncDec(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        const operand = firstNamed(ts_node) orelse return false;
        _ = try self.convertSingle(allocator, operand);

        const op: node.Operator = if (std.mem.eql(u8, ts_kind, "inc_statement"))
            .inc
        else
            .dec;

        const id = try self.out.appendNode(allocator, .unaryExpression, .{}, @backingInt(op));
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertNegatedType(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const operand = firstNamed(ts_node) orelse return false;
        _ = try self.convertSingle(allocator, operand);

        const id = try self.out.appendNode(
            allocator,
            .unaryExpression,
            .{},
            @backingInt(node.Operator.bit_not),
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertBinary(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const op = self.findBinaryOperator(ts_node) orelse return false;
        if (namedNonExtraCount(ts_node) != 2) return false;

        const left = namedAt(ts_node, 0) orelse return false;
        const right = namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(allocator, left);
        _ = try self.convertSingle(allocator, right);

        const id = try self.out.appendNode(allocator, .binaryExpression, .{}, @backingInt(op));
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertUnary(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const op: node.Operator = if (std.mem.eql(u8, ts_node.kind(), "not_operator"))
            .logical_not
        else
            self.findUnaryOperator(ts_node) orelse return false;

        const operand = firstNamed(ts_node) orelse return false;
        _ = try self.convertSingle(allocator, operand);

        const id = try self.out.appendNode(allocator, .unaryExpression, .{}, @backingInt(op));
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertAssignment(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const op = self.findAssignmentOperator(ts_node) orelse .assign;
        if (namedNonExtraCount(ts_node) != 2) return false;

        const target = namedAt(ts_node, 0) orelse return false;
        const value = namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(allocator, target);
        _ = try self.convertSingle(allocator, value);

        const id = try self.out.appendNode(allocator, .assignment, .{}, @backingInt(op));
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertCall(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const callee = field(ts_node, "function") orelse
            field(ts_node, "callee") orelse
            firstNamed(ts_node) orelse return false;

        var args_node = field(ts_node, "arguments") orelse
            field(ts_node, "args");
        if (args_node == null) {
            const named_count = ts_node.namedChildCount();
            var i: u32 = 0;
            while (i < named_count) : (i += 1) {
                const child = ts_node.namedChild(i) orelse continue;
                if (child.eql(callee)) continue;
                if (std.mem.indexOf(u8, child.kind(), "argument") != null) {
                    args_node = child;
                    break;
                }
            }
        }

        _ = try self.convertSingle(allocator, callee);

        const args = if (args_node) |args_ts|
            try self.convertAsBlock(allocator, args_ts)
        else
            BlockValue{ .size = 0 };

        const size: node.BlockSize = @intCast(args.size);
        const id = try self.out.appendNodeWithBlocks(allocator, .call, .{}, node.none_data, &.{size});
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertFunction(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        const name_node = field(ts_node, "name") orelse
            field(ts_node, "declarator") orelse
            firstNamedIdentifier(ts_node);

        const receiver_node = field(ts_node, "receiver");

        const params_node = field(ts_node, "parameters") orelse
            field(ts_node, "params") orelse
            firstNamedContaining(ts_node, "parameter");

        const return_node = field(ts_node, "return_type") orelse
            field(ts_node, "result") orelse
            field(ts_node, "type");

        const body_node = field(ts_node, "body") orelse
            lastNamedSequence(ts_node);

        if (name_node) |name_ts| {
            _ = try self.convertSingle(allocator, name_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        var params_size: node.BlockSize = 0;
        if (receiver_node) |receiver_ts| {
            params_size += @intCast((try self.convertAsBlock(allocator, receiver_ts)).size);
        }
        if (params_node) |params_ts| {
            params_size += @intCast((try self.convertAsBlock(allocator, params_ts)).size);
        }

        if (return_node) |ret_ts| {
            _ = try self.convertSingle(allocator, ret_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const body_size: node.BlockSize = if (body_node) |body_ts|
            @intCast((try self.convertAsBlock(allocator, body_ts)).size)
        else
            0;

        const kind: node.Kind = if (std.mem.eql(u8, ts_kind, "arrow_function") or
            std.mem.eql(u8, ts_kind, "lambda_expression") or
            std.mem.eql(u8, ts_kind, "closure_expression"))
            .lambda
        else
            .function;

        const id = try self.out.appendNodeWithBlocks(allocator, kind, .{}, node.none_data, &.{ params_size, body_size });
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertIf(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const condition = field(ts_node, "condition") orelse firstNamed(ts_node) orelse return false;
        const consequence = field(ts_node, "consequence") orelse
            field(ts_node, "then") orelse
            field(ts_node, "body") orelse
            firstNamedSequence(ts_node) orelse return false;
        const alternative = field(ts_node, "alternative") orelse
            field(ts_node, "else") orelse
            firstElseClause(ts_node);

        _ = try self.convertSingle(allocator, condition);

        const then_block = try self.convertAsBlock(allocator, consequence);
        const if_id = try self.out.appendNodeWithBlocks(
            allocator,
            .ifStatement,
            .{},
            node.none_data,
            &.{@intCast(then_block.size)},
        );
        try values.append(allocator, .{ .node = if_id });

        if (alternative) |alt| {
            if (isAny(alt.kind(), &.{ "else_clause", "else_statement", "else" })) {
                const else_body = field(alt, "body") orelse firstNamedSequence(alt) orelse alt;
                const else_block = try self.convertAsBlock(allocator, else_body);
                const else_id = try self.out.appendNodeWithBlocks(
                    allocator,
                    .elseStatement,
                    .{},
                    node.none_data,
                    &.{@intCast(else_block.size)},
                );
                try values.append(allocator, .{ .node = else_id });
            } else if (isAny(alt.kind(), &.{ "if_statement", "if_expression" })) {
                try self.convertInto(allocator, alt, values);
            } else {
                const else_block = try self.convertAsBlock(allocator, alt);
                const else_id = try self.out.appendNodeWithBlocks(
                    allocator,
                    .elseStatement,
                    .{},
                    node.none_data,
                    &.{@intCast(else_block.size)},
                );
                try values.append(allocator, .{ .node = else_id });
            }
        }

        return true;
    }

    fn convertWhile(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const condition = field(ts_node, "condition") orelse firstNamed(ts_node);
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);

        if (condition) |condition_ts| {
            _ = try self.convertSingle(allocator, condition_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const body_block = if (body) |body_ts|
            try self.convertAsBlock(allocator, body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .whileLoop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertDoWhile(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse lastNamedSequence(ts_node);
        const condition = field(ts_node, "condition") orelse lastNamed(ts_node);
        if (body == null or condition == null) return false;

        const body_block = try self.convertAsBlock(allocator, body.?);
        _ = try self.convertSingle(allocator, condition.?);

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .doWhileLoop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertFor(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const body_node = field(ts_node, "body") orelse lastNamedSequence(ts_node) orelse return false;

        if (firstNamedContaining(ts_node, "range_clause")) |range_clause| {
            const binding = field(range_clause, "left") orelse
                firstNamed(range_clause) orelse return false;
            const iterable = field(range_clause, "right") orelse
                lastNamed(range_clause) orelse return false;

            _ = try self.convertSingle(allocator, binding);
            _ = try self.convertSingle(allocator, iterable);
            const body_block = try self.convertAsBlock(allocator, body_node);

            const id = try self.out.appendNodeWithBlocks(
                allocator,
                .forEachLoop,
                .{},
                node.none_data,
                &.{@intCast(body_block.size)},
            );
            try values.append(allocator, .{ .node = id });
            return true;
        }

        const clause = firstNamedContaining(ts_node, "for_clause") orelse ts_node;
        const init_node = field(clause, "initializer") orelse
            field(clause, "init") orelse
            field(ts_node, "initializer") orelse
            field(ts_node, "init");
        const condition = field(clause, "condition") orelse field(ts_node, "condition");
        const update_node = field(clause, "update") orelse
            field(clause, "increment") orelse
            field(ts_node, "update") orelse
            field(ts_node, "increment");

        if (init_node) |init_ts| {
            _ = try self.convertSingle(allocator, init_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        if (condition) |condition_ts| {
            _ = try self.convertSingle(allocator, condition_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        if (update_node) |update_ts| {
            _ = try self.convertSingle(allocator, update_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const body_block = try self.convertAsBlock(allocator, body_node);
        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .forLoop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertLoop(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse lastNamedSequence(ts_node);
        const condition = field(ts_node, "condition");

        if (condition) |condition_ts| {
            _ = try self.convertSingle(allocator, condition_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const body_block = if (body) |body_ts|
            try self.convertAsBlock(allocator, body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .loop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertOptionalChild(
        self: *Converter,
        allocator: std.mem.Allocator,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
        field_name: []const u8,
    ) !void {
        const child = field(ts_node, field_name) orelse firstNamed(ts_node);
        if (child) |child_ts| {
            _ = try self.convertSingle(allocator, child_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const id = try self.out.appendNode(allocator, kind, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
    }

    fn convertSwitch(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const subject = field(ts_node, "value") orelse
            field(ts_node, "subject") orelse
            field(ts_node, "condition") orelse
            field(ts_node, "expression");

        if (subject) |subject_ts| {
            _ = try self.convertSingle(allocator, subject_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(allocator, body_ts)
        else
            try self.convertCaseChildren(allocator, ts_node);

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .switchStatement,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertCaseChildren(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node) !BlockValue {
        var case_values = std.ArrayList(Value).empty;
        defer case_values.deinit(allocator);

        const count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (!isAny(child.kind(), &.{
                "case_statement",
                "case_clause",
                "switch_case",
                "match_arm",
                "expression_case",
                "type_case",
                "communication_case",
                "default_case",
                "default",
            })) continue;
            try self.convertInto(allocator, child, &case_values);
        }

        return .{ .size = @intCast(case_values.items.len) };
    }

    fn convertCase(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const pattern = field(ts_node, "value") orelse
            field(ts_node, "pattern") orelse
            field(ts_node, "condition") orelse
            field(ts_node, "type") orelse
            field(ts_node, "communication") orelse
            firstNamed(ts_node) orelse return false;
        const body = field(ts_node, "body") orelse
            field(ts_node, "consequence") orelse
            firstNamedSequence(ts_node);

        _ = try self.convertSingle(allocator, pattern);
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(allocator, body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .caseStatement,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertDefaultCase(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(allocator, body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .defaultCase,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertTry(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);
        if (body == null) return false;

        const try_block = try self.convertAsBlock(allocator, body.?);

        var catch_values = std.ArrayList(Value).empty;
        defer catch_values.deinit(allocator);

        const named_count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < named_count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (isAny(child.kind(), &.{ "catch_clause", "except_clause" })) {
                try self.convertInto(allocator, child, &catch_values);
            }
        }

        const catch_size: node.BlockSize = @intCast(catch_values.items.len);

        const finally_node = field(ts_node, "finalizer") orelse
            field(ts_node, "finally") orelse
            field(ts_node, "handler");
        const finally_body = if (finally_node) |finally_ts|
            firstNamedSequence(finally_ts) orelse finally_ts
        else
            null;
        const finally_block = if (finally_body) |finally_ts|
            try self.convertAsBlock(allocator, finally_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .tryStatement,
            .{},
            node.none_data,
            &.{ @intCast(try_block.size), catch_size, @intCast(finally_block.size) },
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertCatchClause(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const parameter = field(ts_node, "parameter") orelse
            field(ts_node, "name") orelse
            field(ts_node, "exception");
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node) orelse return false;

        if (parameter) |parameter_ts| {
            _ = try self.convertSingle(allocator, parameter_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const body_block = try self.convertAsBlock(allocator, body);
        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .catchClause,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertTypeDeclaration(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        const name_node = field(ts_node, "name") orelse firstNamedIdentifier(ts_node);
        const body_node = field(ts_node, "body") orelse firstNamedSequence(ts_node);

        if (name_node) |name_ts| {
            _ = try self.convertSingle(allocator, name_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        var metadata_values = std.ArrayList(Value).empty;
        defer metadata_values.deinit(allocator);

        const named_count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < named_count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (name_node) |name_ts| {
                if (child.eql(name_ts)) continue;
            }
            if (body_node) |body_ts| {
                if (child.eql(body_ts)) continue;
            }
            try self.convertInto(allocator, child, &metadata_values);
        }

        const metadata_size: node.BlockSize = @intCast(metadata_values.items.len);
        const body_block = if (body_node) |body_ts|
            try self.convertAsBlock(allocator, body_ts)
        else
            BlockValue{ .size = 0 };

        const kind = if (std.mem.indexOf(u8, ts_kind, "struct") != null)
            node.Kind.structDeclaration
        else if (std.mem.indexOf(u8, ts_kind, "enum") != null)
            node.Kind.enumDeclaration
        else if (std.mem.indexOf(u8, ts_kind, "interface") != null)
            node.Kind.interfaceDeclaration
        else if (std.mem.indexOf(u8, ts_kind, "trait") != null)
            node.Kind.traitDeclaration
        else
            node.Kind.classDeclaration;

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            kind,
            .{},
            node.none_data,
            &.{ metadata_size, @intCast(body_block.size) },
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertVariableDeclaration(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const name_node = field(ts_node, "name") orelse
            field(ts_node, "left") orelse
            field(ts_node, "pattern") orelse
            firstNamed(ts_node) orelse return false;
        const type_node = field(ts_node, "type");
        const value_node = field(ts_node, "value") orelse
            field(ts_node, "right") orelse
            field(ts_node, "init");

        _ = try self.convertSingle(allocator, name_node);

        if (type_node) |type_ts| {
            _ = try self.convertSingle(allocator, type_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        if (value_node) |value_ts| {
            _ = try self.convertSingle(allocator, value_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const id = try self.out.appendNode(allocator, .variableDeclaration, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertImport(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const name = ts_node.kind();

        if (std.mem.eql(u8, name, "import_declaration")) {
            var found = false;
            const count = ts_node.namedChildCount();
            var i: u32 = 0;
            while (i < count) : (i += 1) {
                const child = ts_node.namedChild(i) orelse continue;
                if (std.mem.eql(u8, child.kind(), "import_spec_list")) {
                    const spec_count = child.namedChildCount();
                    var j: u32 = 0;
                    while (j < spec_count) : (j += 1) {
                        const spec = child.namedChild(j) orelse continue;
                        if (try self.convertImport(allocator, spec, values)) found = true;
                    }
                } else if (std.mem.eql(u8, child.kind(), "import_spec")) {
                    if (try self.convertImport(allocator, child, values)) found = true;
                }
            }
            if (found) return true;
        }

        const path_node = field(ts_node, "path") orelse
            field(ts_node, "source") orelse
            field(ts_node, "module");
        if (path_node) |path_ts| {
            try self.convertOptionalSingle(allocator, field(ts_node, "name"));
            _ = try self.convertSingle(allocator, path_ts);

            const id = try self.out.appendNode(allocator, .importDeclaration, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        const named_count = ts_node.namedChildCount();
        if (named_count == 0 or named_count > 2) return false;

        const first = ts_node.namedChild(0) orelse return false;
        _ = try self.convertSingle(allocator, first);

        if (named_count == 2) {
            const second = ts_node.namedChild(1) orelse return false;
            _ = try self.convertSingle(allocator, second);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const id = try self.out.appendNode(allocator, .importDeclaration, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertTypeAlias(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const name_node = field(ts_node, "name") orelse firstNamed(ts_node) orelse return false;
        const type_node = field(ts_node, "type") orelse namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(allocator, name_node);
        _ = try self.convertSingle(allocator, type_node);

        const id = try self.out.appendNode(allocator, .typeAlias, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertContainer(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !void {
        var elements = std.ArrayList(Value).empty;
        defer elements.deinit(allocator);

        try self.convertSequence(allocator, ts_node, &elements);

        const kind = if (std.mem.indexOf(u8, ts_kind, "map") != null or
            std.mem.indexOf(u8, ts_kind, "dict") != null or
            std.mem.indexOf(u8, ts_kind, "object") != null)
            node.Kind.mapLiteral
        else if (std.mem.indexOf(u8, ts_kind, "tuple") != null)
            node.Kind.tupleLiteral
        else if (std.mem.indexOf(u8, ts_kind, "set") != null)
            node.Kind.setLiteral
        else
            node.Kind.arrayLiteral;

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            kind,
            .{},
            node.none_data,
            &.{@intCast(elements.items.len)},
        );
        try values.append(allocator, .{ .node = id });
    }

    fn convertKeyValue(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const key = field(ts_node, "key") orelse firstNamed(ts_node) orelse return false;
        const value = field(ts_node, "value") orelse namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(allocator, key);
        _ = try self.convertSingle(allocator, value);

        const id = try self.out.appendNode(allocator, .keyValuePair, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertUnaryLike(
        self: *Converter,
        allocator: std.mem.Allocator,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
    ) !void {
        const child = firstNamed(ts_node);
        if (child) |child_ts| {
            _ = try self.convertSingle(allocator, child_ts);
        } else {
            _ = try self.out.appendNone(allocator);
        }

        const id = try self.out.appendNode(allocator, kind, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
    }

    fn convertBinaryLike(
        self: *Converter,
        allocator: std.mem.Allocator,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
        op: ?node.Operator,
    ) !bool {
        if (namedNonExtraCount(ts_node) != 2) return false;

        const left = namedAt(ts_node, 0) orelse return false;
        const right = namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(allocator, left);
        _ = try self.convertSingle(allocator, right);

        const data: u32 = if (op) |operator| @backingInt(operator) else node.none_data;
        const id = try self.out.appendNode(allocator, kind, .{}, data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertMemberAccess(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const object = field(ts_node, "operand") orelse
            field(ts_node, "object") orelse
            field(ts_node, "value") orelse
            firstNamed(ts_node) orelse return false;
        const property = field(ts_node, "field") orelse
            field(ts_node, "property") orelse
            field(ts_node, "name") orelse
            namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(allocator, object);
        _ = try self.convertSingle(allocator, property);

        const id = try self.out.appendNode(allocator, .memberAccess, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertSlice(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const target = field(ts_node, "value") orelse
            field(ts_node, "object") orelse
            firstNamed(ts_node) orelse return false;
        const start = field(ts_node, "start") orelse namedAt(ts_node, 1);
        const end = field(ts_node, "end") orelse namedAt(ts_node, 2);
        const step = field(ts_node, "step") orelse namedAt(ts_node, 3);

        _ = try self.convertSingle(allocator, target);
        try self.convertOptionalSingle(allocator, start);
        try self.convertOptionalSingle(allocator, end);
        try self.convertOptionalSingle(allocator, step);

        const id = try self.out.appendNode(allocator, .slice, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertConditional(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const condition = field(ts_node, "condition") orelse firstNamed(ts_node) orelse return false;
        const then_node = field(ts_node, "consequence") orelse
            field(ts_node, "then") orelse
            namedAt(ts_node, 1) orelse return false;
        const else_node = field(ts_node, "alternative") orelse
            field(ts_node, "else") orelse
            namedAt(ts_node, 2) orelse return false;

        _ = try self.convertSingle(allocator, condition);
        _ = try self.convertSingle(allocator, then_node);
        _ = try self.convertSingle(allocator, else_node);

        const id = try self.out.appendNode(allocator, .conditionalExpression, .{}, node.none_data);
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertNew(self: *Converter, allocator: std.mem.Allocator, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const callee = field(ts_node, "constructor") orelse
            field(ts_node, "type") orelse
            field(ts_node, "function") orelse
            firstNamed(ts_node) orelse return false;
        const args_node = field(ts_node, "arguments") orelse
            field(ts_node, "args");

        _ = try self.convertSingle(allocator, callee);
        const args_block = if (args_node) |args_ts|
            try self.convertAsBlock(allocator, args_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .newExpression,
            .{},
            node.none_data,
            &.{@intCast(args_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertGoStatement(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        if (std.mem.eql(u8, ts_kind, "go_statement")) {
            const expression = firstNamed(ts_node) orelse return false;
            _ = try self.convertSingle(allocator, expression);
            const id = try self.out.appendNode(allocator, .goStatement, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "send_statement")) {
            const channel = field(ts_node, "channel") orelse return false;
            const value_node = field(ts_node, "value") orelse return false;
            _ = try self.convertSingle(allocator, channel);
            _ = try self.convertSingle(allocator, value_node);
            const id = try self.out.appendNode(allocator, .sendStatement, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "receive_statement")) {
            const right = field(ts_node, "right") orelse firstNamed(ts_node) orelse return false;
            try self.convertOptionalSingle(allocator, field(ts_node, "left"));
            _ = try self.convertSingle(allocator, right);
            const id = try self.out.appendNode(allocator, .receiveStatement, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "labeled_statement")) {
            const label_node = field(ts_node, "label") orelse firstNamed(ts_node) orelse return false;
            _ = try self.convertSingle(allocator, label_node);

            var statement: ?ts.Node = null;
            const count = ts_node.namedChildCount();
            var i: u32 = 0;
            while (i < count) : (i += 1) {
                const child = ts_node.namedChild(i) orelse continue;
                if (child.eql(label_node)) continue;
                statement = child;
                break;
            }
            const statement_ts = statement orelse return false;
            const statement_block = try self.convertAsBlock(allocator, statement_ts);

            const id = try self.out.appendNodeWithBlocks(
                allocator,
                .labeledStatement,
                .{},
                node.none_data,
                &.{@intCast(statement_block.size)},
            );
            try values.append(allocator, .{ .node = id });
            return true;
        }

        return false;
    }

    fn convertCompositeLiteral(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const type_node = field(ts_node, "type") orelse firstNamed(ts_node) orelse return false;
        const body_node = field(ts_node, "body") orelse firstNamedSequence(ts_node);

        _ = try self.convertSingle(allocator, type_node);
        const body_block = if (body_node) |body_ts|
            try self.convertAsBlock(allocator, body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            allocator,
            .compositeLiteral,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(allocator, .{ .node = id });
        return true;
    }

    fn convertTypeExpression(
        self: *Converter,
        allocator: std.mem.Allocator,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        if (std.mem.eql(u8, ts_kind, "pointer_type")) {
            const child = firstNamed(ts_node) orelse return false;
            _ = try self.convertSingle(allocator, child);
            const id = try self.out.appendNode(allocator, .pointerType, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "array_type") or
            std.mem.eql(u8, ts_kind, "implicit_length_array_type"))
        {
            const element = field(ts_node, "element") orelse
                lastNamed(ts_node) orelse return false;
            const length = field(ts_node, "length") orelse
                (if (std.mem.eql(u8, ts_kind, "array_type")) namedAt(ts_node, 0) else null);

            if (length) |length_ts| {
                _ = try self.convertSingle(allocator, length_ts);
            } else {
                _ = try self.out.appendNone(allocator);
            }
            _ = try self.convertSingle(allocator, element);

            const id = try self.out.appendNode(allocator, .arrayType, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "slice_type")) {
            const element = field(ts_node, "element") orelse firstNamed(ts_node) orelse return false;
            _ = try self.convertSingle(allocator, element);
            const id = try self.out.appendNode(allocator, .sliceType, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "map_type")) {
            const key = field(ts_node, "key") orelse return false;
            const value_type = field(ts_node, "value") orelse return false;
            _ = try self.convertSingle(allocator, key);
            _ = try self.convertSingle(allocator, value_type);
            const id = try self.out.appendNode(allocator, .mapType, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "channel_type")) {
            const value_type = field(ts_node, "value") orelse firstNamed(ts_node) orelse return false;
            _ = try self.convertSingle(allocator, value_type);
            const id = try self.out.appendNode(allocator, .channelType, .{}, node.none_data);
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "function_type")) {
            const params = field(ts_node, "parameters") orelse
                firstNamedContaining(ts_node, "parameter");
            const result = field(ts_node, "result");

            const params_block = if (params) |params_ts|
                try self.convertAsBlock(allocator, params_ts)
            else
                BlockValue{ .size = 0 };
            try self.convertOptionalSingle(allocator, result);

            const id = try self.out.appendNodeWithBlocks(
                allocator,
                .functionType,
                .{},
                node.none_data,
                &.{@intCast(params_block.size)},
            );
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "generic_type")) {
            const type_node = field(ts_node, "type") orelse firstNamed(ts_node) orelse return false;
            const type_args = field(ts_node, "type_arguments") orelse
                firstNamedContaining(ts_node, "type_arguments");

            _ = try self.convertSingle(allocator, type_node);
            const args_block = if (type_args) |args_ts|
                try self.convertAsBlock(allocator, args_ts)
            else
                BlockValue{ .size = 0 };

            const id = try self.out.appendNodeWithBlocks(
                allocator,
                .genericType,
                .{},
                node.none_data,
                &.{@intCast(args_block.size)},
            );
            try values.append(allocator, .{ .node = id });
            return true;
        }

        if (std.mem.eql(u8, ts_kind, "type_instantiation_expression")) {
            const type_node = field(ts_node, "type") orelse firstNamed(ts_node) orelse return false;
            _ = try self.convertSingle(allocator, type_node);

            var args = std.ArrayList(Value).empty;
            defer args.deinit(allocator);

            const count = ts_node.namedChildCount();
            var i: u32 = 0;
            while (i < count) : (i += 1) {
                const child = ts_node.namedChild(i) orelse continue;
                if (child.eql(type_node)) continue;
                try self.convertInto(allocator, child, &args);
            }

            const id = try self.out.appendNodeWithBlocks(
                allocator,
                .typeInstantiation,
                .{},
                node.none_data,
                &.{@intCast(args.items.len)},
            );
            try values.append(allocator, .{ .node = id });
            return true;
        }

        return false;
    }

    fn convertOptionalSingle(self: *Converter, allocator: std.mem.Allocator, maybe_ts: ?ts.Node) !void {
        if (maybe_ts) |ts_node| {
            _ = try self.convertSingle(allocator, ts_node);
        } else {
            _ = try self.out.appendNone(allocator);
        }
    }

    fn findBinaryOperator(self: *Converter, ts_node: ts.Node) ?node.Operator {
        const count = ts_node.childCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (child.isNamed()) continue;
            if (binaryOperatorForText(self.textOf(child))) |op| return op;
        }

        i = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (!child.isNamed()) continue;
            if (std.mem.indexOf(u8, child.kind(), "operator") == null) continue;
            if (binaryOperatorForText(self.textOf(child))) |op| return op;
        }
        return null;
    }

    fn findAssignmentOperator(self: *Converter, ts_node: ts.Node) ?node.Operator {
        const count = ts_node.childCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (child.isNamed()) continue;
            if (assignmentOperatorForText(self.textOf(child))) |op| return op;
        }

        i = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (!child.isNamed()) continue;
            if (std.mem.indexOf(u8, child.kind(), "operator") == null) continue;
            if (assignmentOperatorForText(self.textOf(child))) |op| return op;
        }
        return null;
    }

    fn findUnaryOperator(self: *Converter, ts_node: ts.Node) ?node.Operator {
        const count = ts_node.childCount();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const child = ts_node.child(i) orelse continue;
            if (child.isNamed()) continue;
            if (unaryOperatorForText(self.textOf(child))) |op| return op;
        }
        const named_count = ts_node.namedChildCount();
        i = 0;
        while (i < named_count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (unaryOperatorForText(self.textOf(child))) |op| return op;
        }
        return null;
    }
};

fn isAny(value: []const u8, candidates: []const []const u8) bool {
    for (candidates) |candidate| {
        if (std.mem.eql(u8, value, candidate)) return true;
    }
    return false;
}

fn isMultiValueKind(name: []const u8) bool {
    return isAny(name, &.{ "if_statement", "if_expression" });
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

fn namedNonExtraCount(ts_node: ts.Node) usize {
    const count = ts_node.namedChildCount();
    var result: usize = 0;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (child.isExtra()) continue;
        result += 1;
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

fn firstNamedIdentifier(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (std.mem.indexOf(u8, child.kind(), "identifier") != null) return child;
    }
    return null;
}

fn firstNamedContaining(ts_node: ts.Node, needle: []const u8) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (std.mem.indexOf(u8, child.kind(), needle) != null) return child;
    }
    return null;
}

fn firstNamedSequence(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (isSequenceKind(child.kind())) return child;
    }
    return null;
}

fn firstElseClause(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (isAny(child.kind(), &.{
            "else_clause",
            "else_statement",
            "else",
            "if_statement",
            "if_expression",
        })) return child;
    }
    return null;
}

fn lastNamedSequence(ts_node: ts.Node) ?ts.Node {
    const count = ts_node.namedChildCount();
    var result: ?ts.Node = null;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const child = ts_node.namedChild(i) orelse continue;
        if (isSequenceKind(child.kind())) result = child;
    }
    return result;
}

test "kind mapping" {
    try std.testing.expectEqual(node.Kind.function, kindForName("function_definition"));
    try std.testing.expectEqual(node.Kind.ifStatement, kindForName("if_statement"));
    try std.testing.expectEqual(node.Kind.identifier, kindForName("identifier"));
    try std.testing.expectEqual(node.Kind.stringLiteral, kindForName("string_literal"));
    try std.testing.expectEqual(node.Kind.unknown, kindForName("mystery"));
}

test "operator mapping" {
    try std.testing.expectEqual(node.Operator.add, binaryOperatorForText("+").?);
    try std.testing.expectEqual(node.Operator.logical_and, binaryOperatorForText("&&").?);
    try std.testing.expectEqual(node.Operator.add_assign, assignmentOperatorForText("+=").?);
    try std.testing.expectEqual(node.Operator.negate, unaryOperatorForText("-").?);
    try std.testing.expect(binaryOperatorForText("???") == null);
}

test "sequence mapping" {
    try std.testing.expect(isSequenceKind("block"));
    try std.testing.expect(isSequenceKind("argument_list"));
    try std.testing.expect(!isSequenceKind("function_definition"));
}
