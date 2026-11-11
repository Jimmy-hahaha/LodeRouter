project('laya', 'cpp',
    version : '1.0.0',
    meson_version : '>=1.1.0',
    default_options : [
        'cpp_std=c++20',
        'buildtype=release',
        'warning_level=3',
    ],
)

cpp = meson.get_compiler('cpp')
fs = import('fs')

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

# ───────── Library ─────────
threads_dep = dependency('threads')

laya_inc = include_directories('.')
private_inc = include_directories('third_party')

laya_lib = static_library('laya',
    'laya.cpp',
    'tokenizer.cpp',
    'onnx_session.cpp',
    include_directories : [laya_inc, private_inc],
    dependencies : [threads_dep, onnxruntime_dep],
)

laya_dep = declare_dependency(
    link_with : laya_lib,
    include_directories : laya_inc,
    dependencies : [threads_dep, onnxruntime_dep],
)

# ───────── CLI ─────────
if get_option('build_cli')
    executable('laya-cli',
        'cli.cpp',
        include_directories : private_inc,
        dependencies : laya_dep,
    )
endif

# ───────── Tests ─────────
if get_option('build_tests')
    model_dir = meson.current_source_dir() / '..'

    engine_smoke = executable('laya-engine-smoke',
        'tests/engine_smoke.cpp',
        dependencies : laya_dep,
    )
    if fs.exists(model_dir / 'model.onnx')
        test('engine_smoke', engine_smoke, args : model_dir)
    endif

    onnx_smoke = executable('laya-onnx-smoke',
        'tests/onnx_session_smoke.cpp',
        include_directories : laya_inc,
        dependencies : laya_dep,
    )
    if fs.exists(model_dir / 'model.onnx')
        test('onnx_session_smoke', onnx_smoke, args : model_dir)
    endif

    tokenizer_parity = executable('laya-tokenizer-parity',
        'tests/tokenizer_parity.cpp',
        include_directories : private_inc,
        dependencies : laya_dep,
    )
    tokenizer_corpus = meson.current_source_dir() / '..' / '..' / 'tools' / 'laya_oracle' / 'reference' / 'tokenizer_corpus.jsonl'
    if fs.exists(tokenizer_corpus)
        test('tokenizer_parity', tokenizer_parity,
            args : [model_dir / 'tokenizer.json', tokenizer_corpus])
    endif
endif
