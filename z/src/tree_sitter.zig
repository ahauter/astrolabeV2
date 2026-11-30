const std = @import("std");
const ts = @import("tree-sitter");
const node = @import("node.zig");
const bonsai = @import("bonsai.zig");

pub const Bonsai = bonsai.Bonsai;
pub const Value = union(enum) {
    node: node.Id,
    block: BlockValue,
};

pub const BlockValue = struct {
    size: node.BlockSize,
};

pub const Options = struct {
    include_extras: bool = false,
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
    .{ "constructor_declaration", .function },
    .{ "generator_function_declaration", .function },
    .{ "generator_function", .function },
    .{ "arrow_function", .lambda },
    .{ "lambda_expression", .lambda },
    .{ "closure_expression", .lambda },

    .{ "parameter", .parameter },
    .{ "formal_parameter", .parameter },
    .{ "parameter_declaration", .parameter },
    .{ "required_parameter", .parameter },
    .{ "optional_parameter", .parameter },
    .{ "variadic_parameter", .parameter },
    .{ "self_parameter", .parameter },
    .{ "receiver", .parameter },

    .{ "variable_declarator", .variableDeclaration },
    .{ "var_spec", .variableDeclaration },
    .{ "const_spec", .variableDeclaration },
    .{ "let_declaration", .variableDeclaration },

    .{ "assignment_expression", .assignment },
    .{ "assignment", .assignment },
    .{ "augmented_assignment_expression", .assignment },
    .{ "augmented_assignment", .assignment },
    .{ "compound_assignment_expr", .assignment },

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
    .{ "match_expression", .switchStatement },
    .{ "match_statement", .switchStatement },
    .{ "select_statement", .switchStatement },
    .{ "case_statement", .caseStatement },
    .{ "case_clause", .caseStatement },
    .{ "switch_case", .caseStatement },
    .{ "match_arm", .caseStatement },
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
    .{ "labeled_statement", .label },
    .{ "label_statement", .label },
    .{ "label", .label },

    .{ "try_statement", .tryStatement },
    .{ "try_expression", .tryStatement },
    .{ "catch_clause", .catchClause },
    .{ "except_clause", .catchClause },

    .{ "import_statement", .importDeclaration },
    .{ "import_declaration", .importDeclaration },
    .{ "import", .importDeclaration },
    .{ "use_declaration", .importDeclaration },
    .{ "use", .importDeclaration },

    .{ "type_alias", .typeAlias },
    .{ "type_alias_declaration", .typeAlias },
    .{ "type_definition", .typeAlias },
    .{ "type_declaration", .typeAlias },

    .{ "class_definition", .classDeclaration },
    .{ "class_declaration", .classDeclaration },
    .{ "class", .classDeclaration },
    .{ "struct_item", .structDeclaration },
    .{ "struct_specifier", .structDeclaration },
    .{ "struct_definition", .structDeclaration },
    .{ "enum_item", .enumDeclaration },
    .{ "enum_declaration", .enumDeclaration },
    .{ "enum_specifier", .enumDeclaration },
    .{ "interface_declaration", .interfaceDeclaration },
    .{ "trait_item", .traitDeclaration },
    .{ "trait_definition", .traitDeclaration },

    .{ "block", .blockStatement },
    .{ "statement_block", .blockStatement },
    .{ "compound_statement", .blockStatement },
    .{ "block_expression", .blockExpression },

    .{ "identifier", .identifier },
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
    .{ "template_string", .stringLiteral },
    .{ "string_content", .stringLiteral },
    .{ "char_literal", .charLiteral },
    .{ "character_literal", .charLiteral },
    .{ "rune_literal", .charLiteral },

    .{ "number", .numberLiteral },
    .{ "integer", .numberLiteral },
    .{ "integer_literal", .numberLiteral },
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
    .{ "composite_literal", .mapLiteral },
    .{ "key_value_pair", .keyValuePair },
    .{ "pair", .keyValuePair },
    .{ "field_initializer", .keyValuePair },
    .{ "property", .keyValuePair },
    .{ "spread_element", .spread },
    .{ "rest_pattern", .spread },
    .{ "splat", .spread },
    .{ "range_expression", .rangeExpression },
});

const binary_ops = std.StaticStringMap(node.Operator).initComptime(.{
    .{ "+", .add },
    .{ "-", .sub },
    .{ "*", .mul },
    .{ "/", .div },
    .{ "%", .mod },
    .{ "**", .pow },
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
    .{ "+", .positive },
    .{ "!", .logical_not },
    .{ "not", .logical_not },
    .{ "~", .bit_not },
    .{ "&", .address_of },
    .{ "*", .deref },
    .{ "++", .inc },
    .{ "--", .dec },
    .{ "...", .spread },
});

const sequence_kinds = std.StaticStringMap(void).initComptime(.{
    .{"block"},
    .{"statement_block"},
    .{"compound_statement"},
    .{"block_expression"},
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
    var result = Bonsai.init(allocator);
    errdefer result.deinit();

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

    fn convertRoot(self: *Converter, ts_node: ts.Node) !node.Id {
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
        if (isSequenceKind(ts_node.kind())) return self.convertBlock(ts_node);

        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertInto(ts_node, &values);
        return .{ .size = @intCast(values.items.len) };
    }

    fn convertSingle(self: *Converter, ts_node: ts.Node) !Value {
        if (isMultiValueKind(ts_node.kind())) return self.convertOpaque(ts_node);

        var values = std.ArrayList(Value).empty;
        defer values.deinit(self.out.allocator);

        try self.convertInto(ts_node, &values);
        if (values.items.len != 1) return error.UnexpectedValueCount;
        return values.items[0];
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

    fn convertInto(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        if (ts_node.isExtra() and !self.options.include_extras) return;

        const name = ts_node.kind();

        if (isAny(name, &.{ "expression_statement", "parenthesized_expression", "parenthesized", "grouped_expression" })) {
            const child = ts_node.namedChild(0) orelse return;
            return self.convertInto(child, values);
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
                values,
                .identifier,
                try self.out.internIdentifier(self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{ "type_identifier", "primitive_type", "type_parameter" })) {
            return self.appendLeaf(
                values,
                .typeIdentifier,
                try self.out.internIdentifier(self.textOf(ts_node)),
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
                values,
                .stringLiteral,
                try self.out.internStringLiteral(self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{ "char_literal", "character_literal", "rune_literal" })) {
            return self.appendLeaf(
                values,
                .charLiteral,
                try self.out.internStringLiteral(self.textOf(ts_node)),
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
                values,
                .numberLiteral,
                try self.out.internNumberLiteral(self.textOf(ts_node)),
            );
        }

        if (isAny(name, &.{ "true", "boolean_literal" })) {
            const text = self.textOf(ts_node);
            const truth = std.mem.eql(u8, text, "true");
            return self.appendLeaf(values, .boolLiteral, @intFromBool(truth));
        }

        if (std.mem.eql(u8, name, "false")) {
            return self.appendLeaf(values, .boolLiteral, 0);
        }

        if (isAny(name, &.{ "null", "nil", "none", "null_literal", "undefined" })) {
            return self.appendLeaf(values, .nullLiteral, node.none_data);
        }

        if (std.mem.eql(u8, name, "iota")) {
            return self.appendLeaf(values, .iota, node.none_data);
        }

        if (std.mem.eql(u8, name, "comment")) {
            return self.appendLeaf(
                values,
                .comment,
                try self.out.internStringLiteral(self.textOf(ts_node)),
            );
        }

        if (isSequenceKind(name)) {
            return self.convertStandaloneBlock(ts_node, values);
        }

        if (isAny(name, &.{
            "binary_expression",
            "comparison_expression",
            "comparison_operator",
            "boolean_operator",
            "arithmetic_expression",
        })) {
            if (try self.convertBinary(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "unary_expression", "not_operator", "unary_operator" })) {
            if (try self.convertUnary(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{
            "assignment_expression",
            "assignment",
            "augmented_assignment_expression",
            "augmented_assignment",
            "compound_assignment_expr",
        })) {
            if (try self.convertAssignment(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{
            "call_expression",
            "call",
            "function_call",
            "method_invocation",
            "invocation_expression",
            "macro_invocation",
        })) {
            if (try self.convertCall(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{
            "function_definition",
            "function_declaration",
            "function_item",
            "method_definition",
            "method_declaration",
            "constructor_declaration",
            "generator_function_declaration",
            "generator_function",
            "arrow_function",
            "lambda_expression",
            "closure_expression",
        })) {
            if (try self.convertFunction(ts_node, values, name)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "if_statement", "if_expression" })) {
            if (try self.convertIf(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "while_statement", "while_expression" })) {
            if (try self.convertWhile(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "do_statement", "do_while_statement" })) {
            if (try self.convertDoWhile(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "for_statement", "for_expression", "for_in_statement", "for_of_statement", "for_range_loop" })) {
            if (try self.convertFor(ts_node, values, name)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "loop_expression", "loop_statement" })) {
            if (try self.convertLoop(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "return_statement", "return_expression" })) {
            return self.convertOptionalChild(values, .returnStatement, ts_node, "value");
        }

        if (isAny(name, &.{ "throw_statement", "raise_statement" })) {
            return self.convertOptionalChild(values, .throwStatement, ts_node, "value");
        }

        if (isAny(name, &.{ "yield_statement", "yield_expression" })) {
            return self.convertOptionalChild(values, .yieldStatement, ts_node, "value");
        }

        if (std.mem.eql(u8, name, "defer_statement")) {
            return self.convertOptionalChild(values, .deferStatement, ts_node, "body");
        }

        if (isAny(name, &.{ "break_statement", "break_expression", "continue_statement", "continue_expression" })) {
            const kind: node.Kind = if (std.mem.indexOf(u8, name, "break") != null)
                .breakStatement
            else
                .continueStatement;
            return self.convertOptionalChild(values, kind, ts_node, "label");
        }

        if (isAny(name, &.{ "switch_statement", "switch_expression", "match_expression", "match_statement", "select_statement" })) {
            if (try self.convertSwitch(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "case_statement", "case_clause", "switch_case", "match_arm" })) {
            if (try self.convertCase(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "default_case", "default" })) {
            if (try self.convertDefaultCase(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (std.mem.eql(u8, name, "fallthrough_statement")) {
            return self.appendLeaf(values, .fallthroughStatement, node.none_data);
        }

        if (isAny(name, &.{ "try_statement", "try_expression" })) {
            if (try self.convertTry(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "catch_clause", "except_clause" })) {
            if (try self.convertCatchClause(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{
            "class_definition",
            "class_declaration",
            "class",
            "struct_item",
            "struct_specifier",
            "struct_definition",
            "enum_item",
            "enum_declaration",
            "enum_specifier",
            "interface_declaration",
            "trait_item",
            "trait_definition",
        })) {
            if (try self.convertTypeDeclaration(ts_node, values, name)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "variable_declarator", "var_spec", "const_spec", "let_declaration" })) {
            if (try self.convertVariableDeclaration(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "import_statement", "import_declaration", "import", "use_declaration", "use" })) {
            if (try self.convertImport(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "type_alias", "type_alias_declaration", "type_definition", "type_declaration" })) {
            if (try self.convertTypeAlias(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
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
            return self.convertContainer(ts_node, values, name);
        }

        if (isAny(name, &.{ "key_value_pair", "pair", "field_initializer", "property" })) {
            if (try self.convertKeyValue(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "spread_element", "rest_pattern", "splat" })) {
            return self.convertUnaryLike(values, .spread, ts_node);
        }

        if (std.mem.eql(u8, name, "range_expression")) {
            return self.convertBinaryLike(values, .rangeExpression, ts_node, null);
        }

        if (isAny(name, &.{
            "selector_expression",
            "field_expression",
            "member_expression",
            "member_access_expression",
            "navigation_expression",
            "attribute",
        })) {
            if (try self.convertMemberAccess(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "index_expression", "subscript_expression", "element_access_expression", "index_access" })) {
            if (try self.convertBinaryLike(values, .indexAccess, ts_node, null)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "slice_expression", "slice" })) {
            if (try self.convertSlice(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (std.mem.eql(u8, name, "conditional_expression") or std.mem.eql(u8, name, "ternary_expression")) {
            if (try self.convertConditional(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (std.mem.eql(u8, name, "await_expression") or std.mem.eql(u8, name, "await")) {
            return self.convertUnaryLike(values, .awaitExpression, ts_node);
        }

        if (isAny(name, &.{ "cast_expression", "type_cast_expression", "type_assertion_expression" })) {
            if (try self.convertBinaryLike(values, .castExpression, ts_node, null)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{ "new_expression", "object_creation_expression" })) {
            if (try self.convertNew(ts_node, values)) return;
            return self.convertOpaqueInto(ts_node, values);
        }

        if (isAny(name, &.{"goto_statement"})) {
            return self.convertOptionalChild(values, .gotoStatement, ts_node, "label");
        }

        if (std.mem.eql(u8, name, "label")) {
            return self.convertOptionalChild(values, .label, ts_node, "label");
        }

        const mapped = kindForName(name);
        if (mapped != .unknown and node.shape(mapped).arity == 0) {
            return self.convertMappedLeaf(ts_node, values, mapped);
        }

        return self.convertOpaqueInto(ts_node, values);
    }

    fn convertStandaloneBlock(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !void {
        const block = try self.convertBlock(ts_node);
        const kind: node.Kind = if (std.mem.eql(u8, ts_node.kind(), "block_expression"))
            .blockExpression
        else
            .blockStatement;
        const id = try self.out.appendNodeWithBlocks(
            kind,
            .{},
            node.none_data,
            &.{block.size},
        );
        try values.append(self.out.allocator, .{ .node = id });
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

    fn convertBinary(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const op = self.findBinaryOperator(ts_node) orelse return false;
        if (namedNonExtraCount(ts_node) != 2) return false;

        const left = namedAt(ts_node, 0) orelse return false;
        const right = namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(left);
        _ = try self.convertSingle(right);

        const id = try self.out.appendNode(.binaryExpression, .{}, @backingInt(op));
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertUnary(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const op: node.Operator = if (std.mem.eql(u8, ts_node.kind(), "not_operator"))
            .logical_not
        else
            self.findUnaryOperator(ts_node) orelse return false;

        const operand = firstNamed(ts_node) orelse return false;
        _ = try self.convertSingle(operand);

        const id = try self.out.appendNode(.unaryExpression, .{}, @backingInt(op));
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertAssignment(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
    ) !bool {
        const op = self.findAssignmentOperator(ts_node) orelse .assign;
        if (namedNonExtraCount(ts_node) != 2) return false;

        const target = namedAt(ts_node, 0) orelse return false;
        const value = namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(target);
        _ = try self.convertSingle(value);

        const id = try self.out.appendNode(.assignment, .{}, @backingInt(op));
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertCall(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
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

        _ = try self.convertSingle(callee);

        const args = if (args_node) |args_ts|
            try self.convertAsBlock(args_ts)
        else
            BlockValue{ .size = 0 };

        const size: node.BlockSize = @intCast(args.size);
        const id = try self.out.appendNodeWithBlocks(.call, .{}, node.none_data, &.{size});
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertFunction(
        self: *Converter,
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

        if (body_node == null) return false;

        if (name_node) |name_ts| {
            _ = try self.convertSingle(name_ts);
        } else {
            _ = try self.out.appendNone();
        }

        var params_size: node.BlockSize = 0;
        if (receiver_node) |receiver_ts| {
            params_size += @intCast((try self.convertAsBlock(receiver_ts)).size);
        }
        if (params_node) |params_ts| {
            params_size += @intCast((try self.convertAsBlock(params_ts)).size);
        }

        if (return_node) |ret_ts| {
            _ = try self.convertSingle(ret_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const body_size: node.BlockSize = @intCast((try self.convertAsBlock(body_node.?)).size);

        const kind: node.Kind = if (std.mem.eql(u8, ts_kind, "arrow_function") or
            std.mem.eql(u8, ts_kind, "lambda_expression") or
            std.mem.eql(u8, ts_kind, "closure_expression"))
            .lambda
        else
            .function;

        const id = try self.out.appendNodeWithBlocks(kind, .{}, node.none_data, &.{ params_size, body_size });
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertIf(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const condition = field(ts_node, "condition") orelse firstNamed(ts_node) orelse return false;
        const consequence = field(ts_node, "consequence") orelse
            field(ts_node, "then") orelse
            field(ts_node, "body") orelse
            namedAt(ts_node, 1) orelse return false;
        const alternative = field(ts_node, "alternative") orelse
            field(ts_node, "else") orelse
            namedAt(ts_node, 2);

        _ = try self.convertSingle(condition);

        const then_block = try self.convertAsBlock(consequence);
        const if_id = try self.out.appendNodeWithBlocks(
            .ifStatement,
            .{},
            node.none_data,
            &.{@intCast(then_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = if_id });

        if (alternative) |alt| {
            if (isAny(alt.kind(), &.{ "else_clause", "else_statement", "else" })) {
                const else_body = field(alt, "body") orelse firstNamedSequence(alt) orelse alt;
                const else_block = try self.convertAsBlock(else_body);
                const else_id = try self.out.appendNodeWithBlocks(
                    .elseStatement,
                    .{},
                    node.none_data,
                    &.{@intCast(else_block.size)},
                );
                try values.append(self.out.allocator, .{ .node = else_id });
            } else if (isAny(alt.kind(), &.{ "if_statement", "if_expression" })) {
                try self.convertInto(alt, values);
            } else {
                const else_block = try self.convertAsBlock(alt);
                const else_id = try self.out.appendNodeWithBlocks(
                    .elseStatement,
                    .{},
                    node.none_data,
                    &.{@intCast(else_block.size)},
                );
                try values.append(self.out.allocator, .{ .node = else_id });
            }
        }

        return true;
    }

    fn convertWhile(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const condition = field(ts_node, "condition") orelse firstNamed(ts_node);
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);

        if (condition) |condition_ts| {
            _ = try self.convertSingle(condition_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .whileLoop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertDoWhile(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse lastNamedSequence(ts_node);
        const condition = field(ts_node, "condition") orelse lastNamed(ts_node);
        if (body == null or condition == null) return false;

        const body_block = try self.convertAsBlock(body.?);
        _ = try self.convertSingle(condition.?);

        const id = try self.out.appendNodeWithBlocks(
            .doWhileLoop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertFor(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        const body_node = field(ts_node, "body") orelse lastNamedSequence(ts_node) orelse return false;

        const is_foreach = std.mem.indexOf(u8, ts_kind, "in") != null or
            std.mem.indexOf(u8, ts_kind, "of") != null or
            std.mem.indexOf(u8, ts_kind, "range") != null or
            field(ts_node, "left") != null or
            field(ts_node, "pattern") != null;

        if (is_foreach) {
            const binding = field(ts_node, "left") orelse
                field(ts_node, "pattern") orelse
                field(ts_node, "variable") orelse
                firstNamed(ts_node) orelse return false;
            const iterable = field(ts_node, "right") orelse
                field(ts_node, "iterable") orelse
                field(ts_node, "value") orelse
                namedAt(ts_node, 1) orelse return false;

            _ = try self.convertSingle(binding);
            _ = try self.convertSingle(iterable);
            const body_block = try self.convertAsBlock(body_node);

            const id = try self.out.appendNodeWithBlocks(
                .forEachLoop,
                .{},
                node.none_data,
                &.{@intCast(body_block.size)},
            );
            try values.append(self.out.allocator, .{ .node = id });
            return true;
        }

        const init_node = field(ts_node, "initializer") orelse field(ts_node, "init");
        const condition = field(ts_node, "condition");
        const update_node = field(ts_node, "update") orelse field(ts_node, "increment");

        if (init_node) |init_ts| {
            _ = try self.convertSingle(init_ts);
        } else {
            _ = try self.out.appendNone();
        }

        if (condition) |condition_ts| {
            _ = try self.convertSingle(condition_ts);
        } else {
            _ = try self.out.appendNone();
        }

        if (update_node) |update_ts| {
            _ = try self.convertSingle(update_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const body_block = try self.convertAsBlock(body_node);
        const id = try self.out.appendNodeWithBlocks(
            .forLoop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertLoop(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse lastNamedSequence(ts_node);
        const condition = field(ts_node, "condition");

        if (condition) |condition_ts| {
            _ = try self.convertSingle(condition_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .loop,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertOptionalChild(
        self: *Converter,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
        field_name: []const u8,
    ) !void {
        const child = field(ts_node, field_name) orelse firstNamed(ts_node);
        if (child) |child_ts| {
            _ = try self.convertSingle(child_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const id = try self.out.appendNode(kind, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertSwitch(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const subject = field(ts_node, "value") orelse
            field(ts_node, "subject") orelse
            field(ts_node, "condition") orelse
            field(ts_node, "expression") orelse
            firstNamed(ts_node) orelse return false;
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);

        _ = try self.convertSingle(subject);
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .switchStatement,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertCase(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const pattern = field(ts_node, "value") orelse
            field(ts_node, "pattern") orelse
            field(ts_node, "condition") orelse
            firstNamed(ts_node) orelse return false;
        const body = field(ts_node, "body") orelse
            field(ts_node, "consequence") orelse
            firstNamedSequence(ts_node);

        _ = try self.convertSingle(pattern);
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .caseStatement,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertDefaultCase(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);
        const body_block = if (body) |body_ts|
            try self.convertAsBlock(body_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .defaultCase,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertTry(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node);
        if (body == null) return false;

        const try_block = try self.convertAsBlock(body.?);

        var catch_values = std.ArrayList(Value).empty;
        defer catch_values.deinit(self.out.allocator);

        const named_count = ts_node.namedChildCount();
        var i: u32 = 0;
        while (i < named_count) : (i += 1) {
            const child = ts_node.namedChild(i) orelse continue;
            if (isAny(child.kind(), &.{ "catch_clause", "except_clause" })) {
                try self.convertInto(child, &catch_values);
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
            try self.convertAsBlock(finally_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .tryStatement,
            .{},
            node.none_data,
            &.{ @intCast(try_block.size), catch_size, @intCast(finally_block.size) },
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertCatchClause(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const parameter = field(ts_node, "parameter") orelse
            field(ts_node, "name") orelse
            field(ts_node, "exception");
        const body = field(ts_node, "body") orelse firstNamedSequence(ts_node) orelse return false;

        if (parameter) |parameter_ts| {
            _ = try self.convertSingle(parameter_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const body_block = try self.convertAsBlock(body);
        const id = try self.out.appendNodeWithBlocks(
            .catchClause,
            .{},
            node.none_data,
            &.{@intCast(body_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertTypeDeclaration(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !bool {
        const name_node = field(ts_node, "name") orelse firstNamedIdentifier(ts_node);
        const body_node = field(ts_node, "body") orelse firstNamedSequence(ts_node);

        if (name_node) |name_ts| {
            _ = try self.convertSingle(name_ts);
        } else {
            _ = try self.out.appendNone();
        }

        var metadata_values = std.ArrayList(Value).empty;
        defer metadata_values.deinit(self.out.allocator);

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
            try self.convertInto(child, &metadata_values);
        }

        const metadata_size: node.BlockSize = @intCast(metadata_values.items.len);
        const body_block = if (body_node) |body_ts|
            try self.convertAsBlock(body_ts)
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
            kind,
            .{},
            node.none_data,
            &.{ metadata_size, @intCast(body_block.size) },
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertVariableDeclaration(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const name_node = field(ts_node, "name") orelse
            field(ts_node, "left") orelse
            field(ts_node, "pattern") orelse
            firstNamed(ts_node) orelse return false;
        const type_node = field(ts_node, "type");
        const value_node = field(ts_node, "value") orelse
            field(ts_node, "right") orelse
            field(ts_node, "init");

        _ = try self.convertSingle(name_node);

        if (type_node) |type_ts| {
            _ = try self.convertSingle(type_ts);
        } else {
            _ = try self.out.appendNone();
        }

        if (value_node) |value_ts| {
            _ = try self.convertSingle(value_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const id = try self.out.appendNode(.variableDeclaration, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertImport(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const named_count = ts_node.namedChildCount();
        if (named_count == 0 or named_count > 2) return false;

        const first = ts_node.namedChild(0) orelse return false;
        _ = try self.convertSingle(first);

        if (named_count == 2) {
            const second = ts_node.namedChild(1) orelse return false;
            _ = try self.convertSingle(second);
        } else {
            _ = try self.out.appendNone();
        }

        const id = try self.out.appendNode(.importDeclaration, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertTypeAlias(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const name_node = field(ts_node, "name") orelse firstNamed(ts_node) orelse return false;
        const type_node = field(ts_node, "type") orelse namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(name_node);
        _ = try self.convertSingle(type_node);

        const id = try self.out.appendNode(.typeAlias, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertContainer(
        self: *Converter,
        ts_node: ts.Node,
        values: *std.ArrayList(Value),
        ts_kind: []const u8,
    ) !void {
        var elements = std.ArrayList(Value).empty;
        defer elements.deinit(self.out.allocator);

        try self.convertSequence(ts_node, &elements);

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
            kind,
            .{},
            node.none_data,
            &.{@intCast(elements.items.len)},
        );
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertKeyValue(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const key = field(ts_node, "key") orelse firstNamed(ts_node) orelse return false;
        const value = field(ts_node, "value") orelse namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(key);
        _ = try self.convertSingle(value);

        const id = try self.out.appendNode(.keyValuePair, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertUnaryLike(
        self: *Converter,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
    ) !void {
        const child = firstNamed(ts_node);
        if (child) |child_ts| {
            _ = try self.convertSingle(child_ts);
        } else {
            _ = try self.out.appendNone();
        }

        const id = try self.out.appendNode(kind, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
    }

    fn convertBinaryLike(
        self: *Converter,
        values: *std.ArrayList(Value),
        kind: node.Kind,
        ts_node: ts.Node,
        op: ?node.Operator,
    ) !bool {
        if (namedNonExtraCount(ts_node) != 2) return false;

        const left = namedAt(ts_node, 0) orelse return false;
        const right = namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(left);
        _ = try self.convertSingle(right);

        const data: u32 = if (op) |operator| @backingInt(operator) else node.none_data;
        const id = try self.out.appendNode(kind, .{}, data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertMemberAccess(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const object = field(ts_node, "operand") orelse
            field(ts_node, "object") orelse
            field(ts_node, "value") orelse
            firstNamed(ts_node) orelse return false;
        const property = field(ts_node, "field") orelse
            field(ts_node, "property") orelse
            field(ts_node, "name") orelse
            namedAt(ts_node, 1) orelse return false;

        _ = try self.convertSingle(object);
        _ = try self.convertSingle(property);

        const id = try self.out.appendNode(.memberAccess, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertSlice(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const target = field(ts_node, "value") orelse
            field(ts_node, "object") orelse
            firstNamed(ts_node) orelse return false;
        const start = field(ts_node, "start") orelse namedAt(ts_node, 1);
        const end = field(ts_node, "end") orelse namedAt(ts_node, 2);
        const step = field(ts_node, "step") orelse namedAt(ts_node, 3);

        _ = try self.convertSingle(target);
        try self.convertOptionalSingle(start);
        try self.convertOptionalSingle(end);
        try self.convertOptionalSingle(step);

        const id = try self.out.appendNode(.slice, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertConditional(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const condition = field(ts_node, "condition") orelse firstNamed(ts_node) orelse return false;
        const then_node = field(ts_node, "consequence") orelse
            field(ts_node, "then") orelse
            namedAt(ts_node, 1) orelse return false;
        const else_node = field(ts_node, "alternative") orelse
            field(ts_node, "else") orelse
            namedAt(ts_node, 2) orelse return false;

        _ = try self.convertSingle(condition);
        _ = try self.convertSingle(then_node);
        _ = try self.convertSingle(else_node);

        const id = try self.out.appendNode(.conditionalExpression, .{}, node.none_data);
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertNew(self: *Converter, ts_node: ts.Node, values: *std.ArrayList(Value)) !bool {
        const callee = field(ts_node, "constructor") orelse
            field(ts_node, "type") orelse
            field(ts_node, "function") orelse
            firstNamed(ts_node) orelse return false;
        const args_node = field(ts_node, "arguments") orelse
            field(ts_node, "args");

        _ = try self.convertSingle(callee);
        const args_block = if (args_node) |args_ts|
            try self.convertAsBlock(args_ts)
        else
            BlockValue{ .size = 0 };

        const id = try self.out.appendNodeWithBlocks(
            .newExpression,
            .{},
            node.none_data,
            &.{@intCast(args_block.size)},
        );
        try values.append(self.out.allocator, .{ .node = id });
        return true;
    }

    fn convertOptionalSingle(self: *Converter, maybe_ts: ?ts.Node) !void {
        if (maybe_ts) |ts_node| {
            _ = try self.convertSingle(ts_node);
        } else {
            _ = try self.out.appendNone();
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
