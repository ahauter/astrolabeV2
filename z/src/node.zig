
pub const Node = union(enum) {
    ifStatement: ifStatementNode,
    elseStatement: elseStatementNode,
    function: functionNode,
    call: callNode,
    variableDeclaration: variableDeclarationNode,
    assignment: assignmentNode,
    parameter: parameterNode,
    identifier: identifierNode,
    typeIdentifier: typeIdentifierNode,
    returnStatement: returnStatementNode,
    condition: conditionNode,
    expression: expressionNode,
    deferStatement: deferStatementNode,
    loopIdentifier: loopIdentifierNode,
    loop: loopNode,
    root: rootNode,
    literal: literalNode,
    iota: iotaNode,
};

pub const ifStatementNode = struct {
    condition: *Node,
    block: *Node,
};
pub const elseStatementNode = struct {
};
pub const functionNode = struct {
};
pub const callNode = struct {
};
pub const variableDeclarationNode = struct {
};
pub const assignmentNode = struct {
};
pub const parameterNode = struct {
};
pub const identifierNode = struct {
};
pub const typeIdentifierNode = struct {
};
pub const returnStatementNode = struct {
};
pub const conditionNode = struct {
};
pub const expressionNode = struct {
};
pub const deferStatementNode = struct {
};
pub const loopIdentifierNode = struct {
};
pub const loopNode = struct {
};
pub const rootNode = struct {
};
pub const literalNode = struct {
};
pub const iotaNode = struct {
};
