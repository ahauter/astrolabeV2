const std = @import("std");
const node = @import("../ast/node.zig");

pub const Id = u32;
pub const none_id: Id = std.math.maxInt(Id);
pub const none_block: u32 = std.math.maxInt(u32);

pub const BlockRef = struct {
    node: node.Id,
    block: u32,
};

pub const EdgeKind = enum(u8) {
    jump,
    true_branch,
    false_branch,
    next_member,
    case_edge,
    default_edge,
    exception_edge,
    back_edge,
    continue_edge,
    break_edge,
    return_edge,
    resume_edge,
    goto_edge,
};

pub fn hasExplicitTarget(kind: EdgeKind) bool {
    return switch (kind) {
        .jump, .true_branch, .false_branch, .case_edge, .default_edge, .exception_edge => true,
        .next_member, .back_edge, .continue_edge, .break_edge, .return_edge, .resume_edge => false,
        .goto_edge => false,
    };
}

pub fn isRelative(kind: EdgeKind) bool {
    return switch (kind) {
        .next_member, .back_edge, .continue_edge, .break_edge, .return_edge, .resume_edge => true,
        .goto_edge => false,
        else => false,
    };
}

pub const Block = struct {
    ref: BlockRef,
    edge_start: u32,
};

pub const FunctionRange = struct {
    name: node.Id,
    ast: node.Id = node.none,
    entry: Id,
    exit: Id,
    block_start: Id,
    block_end: Id,
};

pub const Target = struct {
    block: Id,
    member: u32,
};
