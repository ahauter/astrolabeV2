//! Public entry point for the Bonsai AST package.

pub const node = @import("node.zig");
pub const bonsai = @import("bonsai.zig");
pub const span = @import("span.zig");
pub const tree_sitter = @import("tree_sitter.zig");
pub const zig_frontend = @import("zig_frontend.zig");
pub const c_frontend = @import("c_frontend.zig");
pub const grammar = @import("grammar.zig");
pub const analyze = @import("analyze.zig");
pub const report = @import("report.zig");
pub const cfg = @import("cfg.zig");
pub const cfg_build = @import("cfg_build.zig");
pub const cfg_walk = @import("cfg_walk.zig");
pub const dfg = @import("dfg.zig");
pub const dfg_node = @import("dfg_node.zig");
pub const dfg_build = @import("dfg_build.zig");
pub const dfg_walk = @import("dfg_walk.zig");

pub const Bonsai = bonsai.Bonsai;
pub const Node = node.Node;
pub const Kind = node.Kind;
pub const Cfg = cfg.Cfg;
pub const Dfg = dfg.Dfg;
pub const Diagnostic = analyze.Diagnostic;
pub const Check = analyze.Check;

test {
    _ = @import("bonsai.zig");
    _ = @import("span.zig");
    _ = @import("tree_sitter.zig");
    _ = @import("zig_frontend.zig");
    _ = @import("c_frontend.zig");
    _ = @import("grammar.zig");
    _ = @import("analyze.zig");
    _ = @import("report.zig");
    _ = @import("cfg.zig");
    _ = @import("cfg_build.zig");
    _ = @import("cfg_walk.zig");
    _ = @import("dfg_node.zig");
    _ = @import("dfg.zig");
    _ = @import("dfg_build.zig");
    _ = @import("dfg_walk.zig");
}
