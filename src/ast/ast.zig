//! Convenience facade for the Bonsai AST.

pub const node = @import("node.zig");
pub const Bonsai = @import("bonsai.zig").Bonsai;
pub const span = @import("span.zig");
pub const tree_sitter = @import("../frontend/tree_sitter.zig");
pub const grammar = @import("../frontend/grammar.zig");
pub const analyze = @import("../analyze.zig");
pub const report = @import("../report.zig");
pub const cfg = @import("../cfg/root.zig");
pub const cfg_build = @import("../cfg/build.zig");
pub const cfg_walk = @import("../cfg/walk.zig");
pub const dfg = @import("../dfg/root.zig");
pub const dfg_node = @import("../dfg/node.zig");
pub const dfg_build = @import("../dfg/build.zig");
pub const dfg_walk = @import("../dfg/walk.zig");
pub const Cfg = cfg.Cfg;
pub const Dfg = dfg.Dfg;
