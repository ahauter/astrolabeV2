const ts = @import("tree-sitter");

/// Tree-sitter grammar entry points linked from C.
pub extern fn tree_sitter_go() callconv(.c) *const ts.Language;
pub extern fn tree_sitter_zig() callconv(.c) *const ts.Language;
pub extern fn tree_sitter_c() callconv(.c) *const ts.Language;
