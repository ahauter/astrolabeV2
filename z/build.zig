const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const tree_sitter = b.dependency("tree_sitter", .{
        .target = target,
        .optimize = optimize,
    });
    const tree_sitter_module = tree_sitter.module("tree_sitter");

    const go_grammar = b.dependency("tree_sitter_go", .{});

    const mod = b.addModule("z", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });
    mod.addImport("tree-sitter", tree_sitter_module);
    mod.addCSourceFile(.{
        .file = go_grammar.path("src/parser.c"),
        .flags = &.{"-std=c11"},
    });
    mod.addIncludePath(go_grammar.path("src"));

    const exe = b.addExecutable(.{
        .name = "z",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "z", .module = mod },
            },
        }),
    });
    exe.root_module.addImport("tree-sitter", tree_sitter_module);
    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");

    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);
    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);
    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
}
