project('LodeRouter', 'cpp',
    version : '1.0.0',
    meson_version : '>=1.1.0',
    default_options : [
        'cpp_std=c++20',
        'buildtype=release',
        'warning_level=3',
    ],
)

cpp = meson.get_compiler('cpp')

# ───────── Linker selection (mold with graceful fallback) ─────────
linker = get_option('linker')
mold = find_program('mold', required : false)

if linker == 'mold'
    if not mold.found()
        error('LODEROUTER_LINKER=mold requested, but mold was not found. ' +
              'Install mold or configure with -Dlinker=default.')
    endif
    add_project_link_arguments('-fuse-ld=mold', language : 'cpp')
elif linker == 'auto' and mold.found() and host_machine.system() != 'darwin' and host_machine.system() != 'windows'
    add_project_link_arguments('-fuse-ld=mold', language : 'cpp')
endif

# ───────── Dependencies ─────────
threads_dep = dependency('threads')
openssl_dep = dependency('openssl')
fmt_dep = dependency('fmt', required : false)

common_deps = [threads_dep, openssl_dep]
if fmt_dep.found()
    common_deps += fmt_dep
endif

# ───────── ONNX Runtime ─────────
# Prefer pkg-config (libonnxruntime), then a manual header/library probe.
onnxruntime_root = get_option('onnxruntime_root')
onnxruntime_dep = dependency('onnxruntime', required : false)
if not onnxruntime_dep.found()
    onnxruntime_dep = dependency('libonnxruntime', required : false)
endif

if not onnxruntime_dep.found()
    prefixes = [onnxruntime_root, '/usr/local', '/usr', '/opt/homebrew', '/opt/local']
    include_candidates = []
    library_candidates = []
    foreach prefix : prefixes
        if prefix != ''
            include_candidates += prefix / 'include' / 'onnxruntime'
            include_candidates += prefix / 'include'
            library_candidates += prefix / 'lib'
            library_candidates += prefix / 'lib64'
        endif
    endforeach

    ort_include = []
    foreach dir : include_candidates
        if ort_include.length() == 0 and cpp.has_header('onnxruntime_cxx_api.h', args : ['-I' + dir])
            ort_include = include_directories(dir, is_system : true)
        endif
    endforeach

    ort_library = cpp.find_library('onnxruntime', dirs : library_candidates, required : false)

    if ort_include.length() == 0 or not ort_library.found()
        error('ONNX Runtime was not found. Install the onnxruntime development ' +
              'package (onnxruntime_cxx_api.h + libonnxruntime) or configure with ' +
              '-Donnxruntime_root=<prefix>.')
    endif

    onnxruntime_dep = declare_dependency(
        include_directories : ort_include,
        dependencies : ort_library,
    )
endif

# ───────── Laya judge backend (in-tree laya/cpp runtime) ─────────
# The definitions mirror laya/cpp/meson.build (which exists so the runtime can
# also be configured standalone); meson subprojects cannot point at a nested
# source directory, so the library is declared inline here.
laya_dir = get_option('laya_dir')
if laya_dir == ''
    laya_dir = 'laya/cpp'
elif not is_absolute(laya_dir)
    laya_dir = meson.current_source_dir() / laya_dir
endif

laya_inc = include_directories(laya_dir)
laya_private_inc = include_directories(laya_dir / 'third_party')

laya_lib = static_library('laya',
    laya_dir / 'laya.cpp',
    laya_dir / 'tokenizer.cpp',
    laya_dir / 'onnx_session.cpp',
    include_directories : [laya_inc, laya_private_inc],
    dependencies : [threads_dep, onnxruntime_dep],
)

laya_dep = declare_dependency(
    link_with : laya_lib,
    include_directories : laya_inc,
    dependencies : [threads_dep, onnxruntime_dep],
)

# Build-time default for the laya model dir (auto-detection fallback).
model_dir = get_option('laya_model_dir')
if model_dir == ''
    model_dir = meson.current_source_dir() / 'laya'
elif not is_absolute(model_dir)
    model_dir = meson.current_source_dir() / model_dir
endif

# ───────── Targets ─────────
include_dirs = include_directories('include')

executable('LodeRouter',
    'src/main.cpp',
    include_directories : include_dirs,
    dependencies : common_deps + laya_dep,
    cpp_args : '-DLODEROUTER_LAYA_MODEL_DIR="' + model_dir + '"',
)

executable('config_tool',
    'src/config_tool.cpp',
    include_directories : include_dirs,
    dependencies : common_deps,
)
