//! Public entry point for the Bonsai AST package.

pub const node = @import("ast/node.zig");
pub const bonsai = @import("ast/bonsai.zig");
pub const span = @import("ast/span.zig");
pub const tree_sitter = @import("frontend/tree_sitter.zig");
pub const zig_frontend = @import("frontend/zig_frontend.zig");
pub const c_frontend = @import("frontend/c_frontend.zig");
pub const grammar = @import("frontend/grammar.zig");
pub const analyze = @import("analyze.zig");
pub const report = @import("report.zig");
pub const cfg = @import("cfg/root.zig");
pub const cfg_build = @import("cfg/build.zig");
pub const cfg_walk = @import("cfg/walk.zig");
pub const dfg = @import("dfg/root.zig");
pub const dfg_node = @import("dfg/node.zig");
pub const dfg_build = @import("dfg/build.zig");
pub const dfg_walk = @import("dfg/walk.zig");

pub const Bonsai = bonsai.Bonsai;
pub const Node = node.Node;
pub const Kind = node.Kind;
pub const Cfg = cfg.Cfg;
pub const Dfg = dfg.Dfg;
pub const Diagnostic = analyze.Diagnostic;
pub const Check = analyze.Check;

test {
    _ = @import("ast/bonsai.zig");
    _ = @import("ast/span.zig");
    _ = @import("frontend/tree_sitter.zig");
    _ = @import("frontend/zig_frontend.zig");
    _ = @import("frontend/c_frontend.zig");
    _ = @import("frontend/grammar.zig");
    _ = @import("analyze.zig");
    _ = @import("report.zig");
    _ = @import("cfg/root.zig");
    _ = @import("cfg/build.zig");
    _ = @import("cfg/walk.zig");
    _ = @import("dfg/node.zig");
    _ = @import("dfg/root.zig");
    _ = @import("dfg/build.zig");
    _ = @import("dfg/walk.zig");
}
