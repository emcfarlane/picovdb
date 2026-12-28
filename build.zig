const std = @import("std");

/// The oldest macOS and iOS that the library and the CLI run on.
const APPLE_VERSION: std.Target.Query.OsVersion = .{ .semver = .{ .major = 27, .minor = 0, .patch = 0 } };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // The C API and the wasm module. An app with brushes of its own can do without these.
    const has_brushes = b.option(bool, "brushes", "Have the brushes of src/sculpt.zig in the C API (default: true)") orelse true;

    const mod = b.addModule("picovdb", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe = b.addExecutable(.{ .name = "picovdb", .root_module = cli(b, mod) });
    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");

    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    run_cmd.step.dependOn(b.getInstallStep());

    run_cmd.addPassthruArgs();

    const test_step = b.step("test", "Run tests");
    for ([_]*std.Build.Module{ mod, exe.root_module, cApi(b, target, optimize, has_brushes) }) |module| {
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
    }

    // The CLI for each system, packed for a GitHub release.
    const release_step = b.step("release", "Build the CLI for macOS, Linux and Windows, and pack each");
    for ([_]std.Target.Query{
        .{ .cpu_arch = .aarch64, .os_tag = .macos, .os_version_min = APPLE_VERSION },
        .{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .musl },
        .{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .musl },
        .{ .cpu_arch = .x86_64, .os_tag = .windows },
    }) |query| {
        const program = b.addExecutable(.{
            .name = "picovdb",
            .root_module = cli(b, b.createModule(.{
                .root_source_file = b.path("src/root.zig"),
                .target = b.resolveTargetQuery(query),
                // It opens files that others made. The checks make it about 10% slower.
                .optimize = .ReleaseSafe,
            })),
        });
        program.root_module.strip = true;
        const folder = b.addWriteFiles();
        _ = folder.addCopyFile(program.getEmittedBin(), program.out_filename);
        _ = folder.addCopyFile(b.path("LICENSE"), "LICENSE");

        const name = b.fmt("picovdb-{t}-{t}.tar.gz", .{ query.cpu_arch.?, query.os_tag.? });
        // Without --no-xattrs and the variable, a Mac adds files that only macOS knows.
        const pack = b.addSystemCommand(&.{ "tar", "--no-xattrs", "-czf" });
        pack.setEnvironmentVariable("COPYFILE_DISABLE", "1");
        const archive = pack.addOutputFileArg(name);
        pack.addArg("-C");
        pack.addDirectoryArg(folder.getDirectory());
        pack.addArgs(&.{ program.out_filename, "LICENSE" });
        release_step.dependOn(&b.addInstallFile(archive, b.fmt("release/{s}", .{name})).step);
    }

    // WASM build of the C API (consumed by stl.ts and edit.ts).
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });
    const wasm = b.addExecutable(.{
        .name = "picovdb",
        .root_module = cApi(b, wasm_target, .ReleaseSmall, has_brushes),
    });
    wasm.entry = .disabled; // library, no _start
    wasm.rdynamic = true; // keep `export fn` symbols
    const wasm_step = b.step("wasm", "Build the WASM C API module");
    wasm_step.dependOn(&b.addInstallArtifact(wasm, .{
        .dest_dir = .{ .override = .{ .custom = "wasm" } },
    }).step);

    // Apple static libs -> PicoVDB.xcframework (macOS host only).
    const xcodebuild = b.addSystemCommand(&.{ "xcodebuild", "-create-xcframework" });
    const apple_slices = [_]std.Target.Query{
        // The `zig build-lib -target aarch64-ios` CLI mis-tags Mach-O as macOS;
        // an explicit os_version_min here makes LC_BUILD_VERSION correct.
        .{ .cpu_arch = .aarch64, .os_tag = .ios, .abi = .none, .os_version_min = APPLE_VERSION },
        .{ .cpu_arch = .aarch64, .os_tag = .ios, .abi = .simulator, .os_version_min = APPLE_VERSION },
        .{ .cpu_arch = .aarch64, .os_tag = .macos, .os_version_min = APPLE_VERSION },
    };
    for (apple_slices) |query| {
        const slice_target = b.resolveTargetQuery(query);
        // Emit an object and archive it with Apple's libtool. Zig's own
        // archiver pads members to 2 bytes; Apple's ld requires Mach-O members
        // at 8-byte offsets, so zig-made archives fail to link depending on
        // symbol-table size and member-name length.
        const obj = b.addObject(.{
            .name = "picovdb",
            .root_module = cApi(b, slice_target, .ReleaseFast, has_brushes),
        });
        const libtool = b.addSystemCommand(&.{ "libtool", "-static", "-o" });
        const lib = libtool.addOutputFileArg("libpicovdb.a");
        libtool.addFileArg(obj.getEmittedBin());
        xcodebuild.addArg("-library");
        xcodebuild.addFileArg(lib);
        xcodebuild.addArg("-headers");
        xcodebuild.addDirectoryArg(b.path("include"));
    }
    xcodebuild.addArg("-output");
    const xcframework = xcodebuild.addOutputDirectoryArg("PicoVDB.xcframework");
    const xc_step = b.step("xcframework", "Build PicoVDB.xcframework (macOS host only)");
    xc_step.dependOn(&b.addInstallDirectory(.{
        .source_dir = xcframework,
        .install_dir = .prefix,
        .install_subdir = "PicoVDB.xcframework",
    }).step);
}

/// The CLI, with the library under it.
fn cli(b: *std.Build, library: *std.Build.Module) *std.Build.Module {
    const target = library.resolved_target.?;
    const optimize = library.optimize.?;
    const nanovdb = b.addTranslateC(.{
        .root_source_file = b.path("src/nanovdb.h"),
        .target = target,
        .optimize = optimize,
    });
    nanovdb.addIncludePath(b.dependency("openvdb", .{}).path("nanovdb"));
    return b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "picovdb", .module = library },
            .{ .name = "nanovdb", .module = nanovdb.createModule() },
        },
    });
}

/// The C API, with the library under it.
fn cApi(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, has_brushes: bool) *std.Build.Module {
    const build_options = b.addOptions();
    build_options.addOption(bool, "has_brushes", has_brushes);
    const is_wasm = target.result.cpu.arch.isWasm();
    return b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = if (is_wasm) null else true, // std.heap.c_allocator requires it
        .single_threaded = if (is_wasm) true else null, // std.heap.wasm_allocator requires it
        .imports = &.{ .{ .name = "picovdb", .module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }) }, .{ .name = "options", .module = build_options.createModule() } },
    });
}
