//! Public entry point for the Bonsai AST package.

pub const node = @import("node.zig");
pub const bonsai = @import("bonsai.zig");
pub const tree_sitter = @import("tree_sitter.zig");

pub const Bonsai = bonsai.Bonsai;
pub const Node = node.Node;
pub const Kind = node.Kind;

test {
    _ = @import("bonsai.zig");
    _ = @import("tree_sitter.zig");
}
