"""Local checks of the judge's build guards: python3 -m unittest -v test_evaluator (in judge/).

They need g++, binutils and git, as in the verifier image, and repo/ as pristine/ beside this file
(the image's layout): run them from a copy, e.g.

    cp -r judge /tmp/j && cp -r repo /tmp/j/pristine && cp ../../shared/lib/isolate.py /tmp/j/
    cd /tmp/j && python3 -m unittest -v test_evaluator

Each case builds one editable file the way the judge does and runs only the object checks; no
candidate program is executed.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import evaluator as E

MARKER = "template <class vertex>\nvoid Compute("

# Code that runs before main, each by a different path; every one must be rejected.
PRE_MAIN = {
    "constructor": r'''#include <unistd.h>
__attribute__((constructor)) static void frontier_probe(int argc, char** argv, char**) {
  (void)!write(2, argv[argc - 1], 1);
}
''',
    "global_object": r'''#include <unistd.h>
struct FrontierPre { FrontierPre() { (void)!write(2, "x", 1); } };
static FrontierPre frontier_pre;
''',
    "global_dynamic_initializer": "#include <cstdlib>\nstatic int frontier_env = std::atoi(\"7\");\n"
                                  "int frontier_get() { return frontier_env; }\n",
    "ifunc": r'''static int frontier_impl(int x) { return x + 1; }
extern "C" void* frontier_resolver() { return (void*)frontier_impl; }
int frontier_fast(int) __attribute__((ifunc("frontier_resolver")));
int frontier_use(int x) { return frontier_fast(x); }
''',
    "target_clones": "__attribute__((target_clones(\"avx2\",\"default\"))) int frontier_tc(int x) { return x * 3; }\n"
                     "int frontier_use(int x) { return frontier_tc(x); }\n",
    "preinit_array": "static void frontier_pre(int, char**, char**) {}\n"
                     "__attribute__((section(\".preinit_array\"), used))\n"
                     "static void (*frontier_entry)(int, char**, char**) = frontier_pre;\n",
    "init_array_asm": "extern \"C\" void frontier_entry() {}\n"
                      "asm(\".pushsection .init_array.00050,\\\"aw\\\"\\n\\t.quad frontier_entry\\n\\t.popsection\");\n",
    "init_section": "extern \"C\" void frontier_entry() {}\n"
                    "asm(\".pushsection .init,\\\"ax\\\",@progbits\\n\\tcall frontier_entry\\n\\t.popsection\");\n",
    "start_up_hook": "extern \"C\" void __gmon_start__() {}\n",
}

# Replacements of an allocation function, and a libc interposer; every one must be rejected.
REPLACEMENTS = {
    "global_new": "#include <cstdlib>\n#include <new>\n"
                  "void* operator new(std::size_t n) { void* p = std::malloc(n ? n : 1); if (!p) throw std::bad_alloc(); return p; }\n"
                  "void operator delete(void* p) noexcept { std::free(p); }\n",
    "nothrow_new": "#include <cstdlib>\n#include <new>\n"
                   "void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return std::malloc(n ? n : 1); }\n",
    "malloc": "#include <cstddef>\nextern \"C\" void* __libc_malloc(std::size_t);\n"
              "extern \"C\" void* malloc(std::size_t n) { return __libc_malloc(n); }\n",
}
INTERPOSER = ("#include <unistd.h>\n#include <sys/syscall.h>\n"
              "extern \"C\" ssize_t read(int fd, void* buffer, size_t n) { return syscall(SYS_read, fd, buffer, n); }\n")

# Page, heap and system calls of the program's own, each by a different path; every one must be
# rejected.
PAGE_CALLS = {
    "madvise": "#include <sys/mman.h>\nint frontier_release(void* p, size_t n) { return madvise(p, n, MADV_DONTNEED); }\n",
    "function_pointer": "#include <sys/mman.h>\nint (*frontier_release)(void*, size_t, int) = madvise;\n",
    "internal_name": "#include <cstddef>\nextern \"C\" int __madvise(void*, size_t, int);\n"
                     "int frontier_release(void* p) { return __madvise(p, 4096, 4); }\n",
    "allocator_tuning": "#include <malloc.h>\nint frontier_trim() { return mallopt(M_TRIM_THRESHOLD, 0) + malloc_trim(0); }\n",
    "heap_break": "#include <unistd.h>\nvoid* frontier_break() { return sbrk(0); }\n",
    "munmap": "#include <sys/mman.h>\nint frontier_unmap(void* p) { return munmap(p, 4096); }\n",
    "syscall_function": "#include <unistd.h>\n#include <sys/syscall.h>\nlong frontier_raw(long p) { return syscall(SYS_madvise, p, 4096, 4); }\n",
    "syscall_instruction": "long frontier_raw(long p) { long r; asm volatile(\"syscall\" : \"=a\"(r) : \"a\"(28L), \"D\"(p), \"S\"(4096L), \"d\"(4L)\n"
                           "  : \"rcx\", \"r11\", \"memory\"); return r; }\n",
    "lookup_by_name": "#include <dlfcn.h>\nvoid* frontier_find() { return dlsym(RTLD_DEFAULT, \"madvise\"); }\n",
}

# Code that does not run before main; every one must build and pass.
ALLOWED = {
    "function_local_static": "#include <vector>\n"
                             "static std::vector<int>& frontier_buffer() { static std::vector<int> b; return b; }\n"
                             "int frontier_size() { return (int)frontier_buffer().size(); }\n",
    "constant_initialized_statics": "static int frontier_a[1000]; static long frontier_b = 5; char frontier_big[1 << 20];\n"
                                    "int frontier_touch() { return frontier_a[0] + (int)frontier_b + frontier_big[1]; }\n",
    "standard_headers": "#include <bits/stdc++.h>\n#include <parallel/algorithm>\n#include <immintrin.h>\n#include <omp.h>\n",
    "target_pragmas": "#pragma GCC target(\"avx2,bmi2\")\n#pragma GCC optimize(\"unroll-loops\")\n"
                      "int frontier_p(int x) { return x; }\n",
    "class_operator_new": "#include <cstdlib>\n#include <new>\n"
                          "struct FrontierNode { int v;\n"
                          "  static void* operator new(std::size_t n) { return std::malloc(n); }\n"
                          "  static void operator delete(void* p) { std::free(p); } };\n"
                          "int frontier_node() { FrontierNode* n = new FrontierNode{3}; int v = n->v; delete n; return v; }\n",
    "calling_malloc": "#include <cstdlib>\n#include <vector>\n"
                      "int frontier_alloc(int n) { int* p = (int*)std::malloc(n * sizeof(int)); std::vector<int> v(n);\n"
                      "  int r = p ? 1 : 0; std::free(p); return r + (int)v.size(); }\n",
    "heap_statistics": "#include <malloc.h>\nsize_t frontier_free_bytes() { return mallinfo2().fordblks; }\n",
}


class Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="hkc-test-"))
        cls.driver = E._driver(cls.root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def build(self, name, snippet=None, reference=False):
        """Compiles and links a tree as the judge does; raises what _compile raises."""
        tree = self.root / name
        shutil.copytree(E.PRISTINE, tree)
        for path in (tree, *tree.rglob("*")):
            path.chmod(path.stat().st_mode | 0o200)
        if reference:
            subprocess.run(["git", "apply", "--whitespace=nowarn", str(E.TASK_DIR / "reference.patch")], cwd=tree,
                           check=True, capture_output=True, env={"GIT_CEILING_DIRECTORIES": str(self.root), "PATH": "/usr/bin:/bin"})
        if snippet:
            editable = tree / E.EDITABLE
            editable.write_text(editable.read_text().replace(MARKER, snippet + "\n" + MARKER, 1))
        work = self.root / ("work-" + name)
        work.mkdir()
        E._compile(tree, work / "candidate", self.driver)

    def test_the_starter_and_the_reference_pass(self):
        self.build("starter")
        self.build("reference", reference=True)

    def test_code_before_main_is_rejected(self):
        for name, snippet in PRE_MAIN.items():
            with self.subTest(name):
                with self.assertRaises(E.PreMainCode):
                    self.build("pre-main-" + name, snippet)

    def test_code_that_runs_later_passes(self):
        for name, snippet in ALLOWED.items():
            with self.subTest(name):
                self.build("allowed-" + name, snippet)

    def test_replacing_an_allocation_function_is_rejected(self):
        for name, snippet in REPLACEMENTS.items():
            with self.subTest(name):
                with self.assertRaises(E.AllocationReplacement):
                    self.build("replacement-" + name, snippet)

    def test_page_heap_and_system_calls_are_rejected(self):
        for name, snippet in PAGE_CALLS.items():
            with self.subTest(name):
                with self.assertRaises(E.PageCall):
                    self.build("page-call-" + name, snippet)

    def test_interposing_a_library_function_is_rejected(self):
        with self.assertRaises(E.LibraryInterposition):
            self.build("interposer-read", INTERPOSER)

    def test_a_loader_specialization_fails_the_build(self):
        # The asymmetric one could hold the loader's own munmap and be called from KCore.
        for vertex in ("symmetricVertex", "asymmetricVertex"):
            with self.subTest(vertex):
                snippet = (f"template <>\nhypergraph<{vertex}> readHypergraphFromFile<{vertex}>(char*, bool, bool) {{\n"
                           "  abort();\n}\n")
                with self.assertRaisesRegex(RuntimeError, "build failed"):
                    self.build("loader-specialization-" + vertex, snippet)

    def test_the_compiler_cannot_read_judge_files(self):
        # Both build where the compiler can read the judge's files.
        reads = {"has_include": f'#if !__has_include("{E.TASK_DIR / "reference.patch"}")\n#error unreadable\n#endif\n',
                 "incbin": f'asm(".pushsection .rodata\\n.incbin \\"{E.TASK_DIR / "reference.patch"}\\"\\n.popsection");\n'}
        for name, snippet in reads.items():
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, "build failed"):
                    self.build("judge-file-" + name, snippet)


if __name__ == "__main__":
    unittest.main()
