const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const tree_sitter_options = b.addOptions();
    tree_sitter_options.addOption(bool, "enable_wasm", false);

    const tree_sitter_module = b.createModule(.{
        .root_source_file = b.path("third_party/tree_sitter/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    tree_sitter_module.addImport("build", tree_sitter_options.createModule());
    tree_sitter_module.addCSourceFile(.{
        .file = b.path("third_party/tree_sitter/lib/src/lib.c"),
        .flags = &.{"-std=c11"},
    });
    tree_sitter_module.addIncludePath(b.path("third_party/tree_sitter/lib/include"));
    tree_sitter_module.addIncludePath(b.path("third_party/tree_sitter/lib/src"));
    tree_sitter_module.addIncludePath(b.path("third_party/tree_sitter/lib/src/wasm"));
    tree_sitter_module.addCMacro("_POSIX_C_SOURCE", "200112L");
    tree_sitter_module.addCMacro("_DEFAULT_SOURCE", "");
    tree_sitter_module.addCMacro("_BSD_SOURCE", "");
    tree_sitter_module.addCMacro("_DARWIN_C_SOURCE", "");

    const go_grammar = b.dependency("tree_sitter_go", .{});
    const zig_grammar = b.dependency("tree_sitter_zig", .{});
    const c_grammar = b.dependency("tree_sitter_c", .{});

    const mod = b.addModule("z", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .link_libc = true,
    });
    mod.addImport("tree-sitter", tree_sitter_module);
    mod.addCSourceFile(.{
        .file = go_grammar.path("src/parser.c"),
        .flags = &.{"-std=c11"},
    });
    mod.addIncludePath(go_grammar.path("src"));
    mod.addCSourceFile(.{
        .file = zig_grammar.path("src/parser.c"),
        .flags = &.{"-std=c11"},
    });
    mod.addIncludePath(zig_grammar.path("src"));
    mod.addCSourceFile(.{
        .file = c_grammar.path("src/parser.c"),
        .flags = &.{"-std=c11"},
    });
    mod.addIncludePath(c_grammar.path("src"));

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

    const scrape_mod = b.createModule(.{
        .root_source_file = b.path("src/scrape/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const scrape_exe = b.addExecutable(.{
        .name = "z-scrape",
        .root_module = scrape_mod,
    });
    b.installArtifact(scrape_exe);

    const validate_exe = b.addExecutable(.{
        .name = "z-validate",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validate/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "z", .module = mod },
            },
        }),
    });
    b.installArtifact(validate_exe);

    const run_step = b.step("run", "Run the app");

    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const scrape_step = b.step("scrape", "Run the GitHub scraper");
    const scrape_cmd = b.addRunArtifact(scrape_exe);
    scrape_cmd.addPassthruArgs();
    scrape_step.dependOn(&scrape_cmd.step);

    const validate_step = b.step("validate", "Run differential validation against the Go toolchain");
    const validate_cmd = b.addRunArtifact(validate_exe);
    validate_cmd.addPassthruArgs();
    validate_step.dependOn(&validate_cmd.step);

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);
    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);
    const scrape_tests = b.addTest(.{
        .root_module = scrape_mod,
    });
    const run_scrape_tests = b.addRunArtifact(scrape_tests);
    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
    test_step.dependOn(&run_scrape_tests.step);
}
