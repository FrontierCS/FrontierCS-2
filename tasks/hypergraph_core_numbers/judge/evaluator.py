#!/usr/bin/env python3
"""Judge of hypergraph_core_numbers: evaluate(tree) on the shared verifier.

`tree` is pristine/ with only apps/hyper/HyperKCore-Efficient.C and files below
apps/hyper/frontier_solution/ overlaid. check_tree keeps the original Compute body and the
KCore result boundary (out_of_scope); a program that defines a symbol exported by a linked
library or a global allocation or deallocation function (replaceable operator new/delete
included), adds code that runs before main (an entry in a start-up table, a dynamic
initializer the pristine file lacks, an ifunc, a start-up hook), or calls a page, heap or
system-call function (PAGE_CALLS, or a system call instruction) outside the shipped headers'
own code, is rejected after the build (content_policy). ligra.h's main and the loader are
compiled from the pristine headers in a translation unit of their own, with every symbol but
main local, so the editable file cannot replace them; it is compiled with explicit
instantiations of Compute and of the symmetric loader force-included, so an explicit
specialization of those fails the build. The editable unit is compiled in an instance of the
shared isolate that reads only a copy of the tree and the system headers, so an #include or
.incbin of a judge file fails the build. The original ligra.h -> Compute -> KCore spine runs in
fresh confined processes (the shared isolate: no judge access, a new private TMPDIR, no forks),
so no state survives between repeats; every execution's cores are oracle-checked. A one-thread
execution caps OpenMP at one thread and cannot start any other.

Score: t = median over the active workloads of the candidate's seven-run median eight-thread
runtime (seconds, verifier-timed); raw_score = score_unbounded = 100*exp(-t/0.25). Any failure
or wrong core number is a scored zero; a failing reference raises.

Metrics (one beat_spec_workload_passes row per workload; development: 2, final: 4):
  runtime_seconds             eight-thread median; lower; passes if C <= 0.97 * R
  sequential_runtime_seconds  one-thread median; lower; passes if C <= 0.97 * R and every
                              one-thread run succeeded with exact cores
beats_reference = 1 iff all guards and executions are exact and every workload passes both.
The metric definitions before the task.toml migration are kept in the authoring records.
"""
from __future__ import annotations
import hashlib, heapq, json, math, os, re, shlex, shutil, statistics, struct, subprocess, sys, tempfile
from pathlib import Path
TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))
import isolate  # the shared launcher, beside edit_scope in the Verifier base

REPEATS = 7
MIN_SPEEDUP = 0.03
# Beat spec v2: the paper's Table 3 reports both T1 (one thread) and parallel
# times for work-efficient k-core. runtime_seconds keeps the eight-thread
# measurement; sequential_runtime_seconds adds the same program on one thread.
PARALLEL_THREADS = 8
SEQUENTIAL_THREADS = 1
METRICS = ("runtime_seconds", "sequential_runtime_seconds")
# Exactly the headers the original HyperKCore-Efficient.C includes after
# `#define HYPER 1`, in its order; ligra.h (main) and hypergraphIO.h/IO.h (the
# loader) are in hygra.h's include closure.
FRAMEWORK_HEADERS = ("hygra.h", "index_map.h", "bucket.h", "edgeMapReduce.h")
# Force-included after the framework headers into the editable unit: explicit
# instantiations of Compute, which the separate driver object calls, for the
# driver's four vertex types, and of every loader template the driver calls.
# They make the editable unit emit every Compute the driver needs, and an
# explicit specialization of any of them a compile error ("specialization after
# instantiation"), so a loader function in the editable unit is the shipped one.
VERTICES = ("symmetricVertex", "asymmetricVertex", "compressedSymmetricVertex", "compressedAsymmetricVertex")
PRELUDE = "".join(f"template void Compute<{v}>(hypergraph<{v}>&, commandLine);\n" for v in VERTICES) + "".join(
    f"template hypergraph<{v}> readHypergraph<{v}>(char*, bool, bool, bool, bool);\n"
    f"template hypergraph<{v}> readHypergraphFromFile<{v}>(char*, bool, bool);\n"
    f"template hypergraph<{v}> readHypergraphFromBinary<{v}>(char*, bool);\n"
    for v in ("symmetricVertex", "asymmetricVertex")) + "".join(
    f"template hypergraph<{v}> readCompressedHypergraph<{v}>(char*, bool, bool);\n"
    for v in ("compressedSymmetricVertex", "compressedAsymmetricVertex"))


class LibraryInterposition(RuntimeError):
    """The candidate program defines a symbol a linked library exports (a rejection)."""


class AllocationReplacement(LibraryInterposition):
    """The candidate program defines a global allocation or deallocation function (a rejection)."""


class PreMainCode(RuntimeError):
    """The candidate program adds code that runs before main (a rejection)."""


class PageCall(RuntimeError):
    """The candidate program calls a page, heap or system-call function itself (a rejection)."""


class ReferenceVerificationError(RuntimeError):
    """The withheld reference or another trusted input failed.

    A failed verification, never a candidate score: it propagates to the
    verifier adapter, which reports evaluator_error.
    """
DEV = [("feedback-a", "feedback-a.adj"), ("feedback-b", "feedback-b.adj")]
FINAL = DEV + [("graded-a", "graded-a.adj"), ("graded-b", "graded-b.adj")]
GUARDS = [
    ("isolates", 5, [[0,1]]),
    ("overlap-duplicate", 5, [[0,1,2],[1,2,3],[0,1,2]]),
    ("singletons-cascade", 6, [[0],[0,1],[1,2],[2,3,4],[3,4]]),
]

PRISTINE = TASK_DIR/"pristine"
EDITABLE = "apps/hyper/HyperKCore-Efficient.C"

def _test_generated(nv, nh, card, seed):
    # SplitMix-style deterministic membership generation, with deliberately irregular edge sizes.
    x = seed & ((1<<64)-1); edges=[]
    def nxt():
        nonlocal x
        x=(x+0x9E3779B97F4A7C15)&((1<<64)-1); z=x
        z=((z^(z>>30))*0xBF58476D1CE4E5B9)&((1<<64)-1)
        z=((z^(z>>27))*0x94D049BB133111EB)&((1<<64)-1)
        return z^(z>>31)
    for e in range(nh):
        k = max(1, card + int(nxt()%5)-2)
        members=set()
        while len(members)<k: members.add(nxt()%nv)
        edges.append(sorted(members))
    # Ensure a modest isolate tail and a long overlapping cascade component.
    cap=max(1,nv-32)
    edges=[sorted({v%cap for v in edge}) for edge in edges]
    for i in range(31): edges[i]=[i,i+1]
    return edges

def _read_graph(path):
    """Read the exact text format emitted by upstream utils/randHypergraph."""
    with path.open() as source:
        tokens=(token for line in source for token in line.split())
        if next(tokens)!="AdjacencyHypergraph": raise RuntimeError("invalid retained workload")
        nv,mv,nh,mh=(int(next(tokens)) for _ in range(4))
        for _ in range(nv+mv): int(next(tokens))
        oh=[int(next(tokens)) for _ in range(nh)]
        eh=[int(next(tokens)) for _ in range(mh)]
        try: next(tokens); raise RuntimeError("trailing retained workload data")
        except StopIteration: pass
    if mv!=mh: raise RuntimeError("asymmetric retained workload")
    ends=oh[1:]+[mh]
    return nv,[eh[start:end] for start,end in zip(oh,ends)]

def _write_graph(path, nv, edges):
    byv=[[] for _ in range(nv)]
    for e, members in enumerate(edges):
        for v in members: byv[v].append(e)
    ev=[x for row in byv for x in row]; eh=[x for row in edges for x in row]
    ov=[]; p=0
    for row in byv: ov.append(p); p+=len(row)
    oh=[]; p=0
    for row in edges: oh.append(p); p+=len(row)
    values=["AdjacencyHypergraph",str(nv),str(len(ev)),str(len(edges)),str(len(eh))]
    values += map(str,ov); values += map(str,ev); values += map(str,oh); values += map(str,eh)
    path.write_text("\n".join(values)+"\n")

def _oracle(nv, edges):
    incident=[[] for _ in range(nv)]
    for e, members in enumerate(edges):
        for v in members: incident[v].append(e)
    deg=[len(x) for x in incident]; live_e=[True]*len(edges); live_v=[True]*nv
    heap=[(deg[v],v) for v in range(nv)]; heapq.heapify(heap); core=[0]*nv
    left=nv
    while left:
        d,v=heapq.heappop(heap)
        if not live_v[v] or d!=deg[v]: continue
        live_v[v]=False; left-=1; core[v]=d
        for e in incident[v]:
            if not live_e[e]: continue
            live_e[e]=False
            for u in edges[e]:
                if live_v[u] and deg[u]>d:
                    deg[u]=max(d,deg[u]-1); heapq.heappush(heap,(deg[u],u))
    return core

def _observed(text):
    # The public Compute body stays exact; only this private copy observes its result.
    pristine=(PRISTINE/EDITABLE).read_text()
    marker="template <class vertex>\nvoid Compute("
    frozen=marker+pristine.split(marker,1)[1]
    if text.count(frozen)!=1: raise RuntimeError("original Compute wiring was changed")
    needle="  auto cores = KCore(GA, num_buckets);"
    if text.count(needle)!=1: raise RuntimeError("KCore result boundary was changed")
    observation='\n  if (GA.nv && !cores.s) std::exit(2);\n  std::ostringstream frontier_observation; frontier_observation << "FRONTIER_CORES";\n  for (size_t i=0;i<GA.nv;i++) frontier_observation << " " << cores.s[i];\n  std::cerr << frontier_observation.str() << std::endl;'
    return "#include <sstream>\n"+text.replace(needle,needle+observation)

def _command(root, source, target, *extra):
    # The fixed framework (driver, loader, hygra) is parsed before any line of
    # the translation unit: the original file's prologue is force-included, so
    # macros the solver defines later cannot rewrite framework or loader code,
    # and the solver's own includes of these headers are no-ops under their
    # #pragma once guards.
    framework=[arg for header in FRAMEWORK_HEADERS for arg in ("-include",str(root/"ligra"/header))]
    return ["g++","-std=c++14","-fopenmp","-O3","-DOPENMP","-DBYTERLE","-DHYPER=1","-include","cstdint",*framework,*extra,"-I",str(root/"ligra"),"-I",str(root/"apps/hyper"),"-c","-o",str(target),str(source)]

def _driver(work):
    """ligra.h's main and the loader, compiled from the pristine headers alone in
    a translation unit of their own, with every symbol but main made local.

    Nothing in the editable unit (an explicit specialization, an overload found
    by argument-dependent lookup, a redeclaration) can reach this code, and no
    definition there can preempt one of its definitions at link time; the
    library symbols it calls are guarded by _reject_library_interposition.
    """
    source=work/"driver.C"; source.write_text("")
    obj=work/"driver.o"; own=work/"driver-own.o"
    try:
        for argv in (_command(PRISTINE,source,obj),
                     ["ld","-r","--force-group-allocation","-o",str(own),str(obj)],
                     ["objcopy","--keep-global-symbol=main",str(own)]):
            subprocess.run(argv,check=True,capture_output=True,timeout=90)
    except (OSError, subprocess.SubprocessError) as error:
        raise ReferenceVerificationError("the fixed driver did not build") from error
    return own

def _compile_units(repo, sources):
    """Each of `sources` ({name: text}) compiled with the prelude, side by side in one isolate
    instance working on a copy of `repo`; {name: object bytes, or None if it did not build}."""
    jobs="".join("{ "+shlex.join(_command(Path("{work}"),"{in}/"+name+".C","{tmp}/"+name+".o","-include","{in}/prelude.h"))
                 +" >/dev/null 2>&1 && cp {tmp}/"+name+".o {out}/; } &\n" for name in sources)
    result=isolate.run(["sh","-c",jobs+"wait\n"],tree=str(repo),timeout_seconds=90,
                       inputs={"prelude.h":PRELUDE.encode(),**{name+".C":text.encode() for name,text in sources.items()}},
                       outputs=[name+".o" for name in sources],output_bytes=64<<20)
    if result.limit: raise RuntimeError("build failed")
    return {name:result.outputs.get(name+".o") for name in sources}

def _compile(repo, out, driver):
    text=_observed((Path(repo)/"apps/hyper/HyperKCore-Efficient.C").read_text())
    # Baseline: the pristine editable file (the KCore stub, no solver code),
    # observed and compiled with exactly the same flags and paths.
    baseline=_observed((PRISTINE/EDITABLE).read_text())
    obj=Path(out).with_suffix(".o"); bobj=Path(out).with_name(Path(out).name+"-baseline.o"); linkmap=Path(out).with_suffix(".map")
    objects=_compile_units(repo,{"candidate":text,"baseline":baseline})
    if not objects["candidate"]: raise RuntimeError("build failed")
    if not objects["baseline"]: raise RuntimeError("symbol inspection failed")
    obj.write_bytes(objects["candidate"]); bobj.write_bytes(objects["baseline"])
    # The editable unit's own main (from the force-included ligra.h) is made
    # local, so the program's main, and every load, is the driver's.
    linked=obj.with_name(obj.stem+"-linked.o")
    p=subprocess.run(["objcopy","--localize-symbol=main",str(obj),str(linked)],capture_output=True,timeout=90)
    if p.returncode: raise RuntimeError("build failed")
    p=subprocess.run(["g++","-fopenmp","-O3","-o",str(out),str(driver),str(linked),"-Wl,-Map="+str(linkmap)],capture_output=True,text=True,timeout=90)
    if p.returncode: raise RuntimeError("build failed")
    candidate=_ElfObject(obj); baseline=_ElfObject(bobj)
    exported,hooks=_link_symbols(linkmap,Path(out),{Path(driver).resolve(),linked.resolve()})
    _reject_library_interposition(candidate,baseline,exported)
    _reject_pre_main(candidate,baseline,hooks)
    _reject_page_calls(candidate,baseline,obj,bobj)

# The global allocation and deallocation functions: every replaceable operator
# new/new[]/delete/delete[] (C++14 [replacement.functions], with the C++17
# aligned forms; placement new is not one) and the C allocator family. A
# program may not define any of them: the driver and the loader allocate through
# them, so a definition would run candidate code inside the fixed load.
ALLOCATION=frozenset(
    [new+suffix for new in ("_Znwm","_Znam") for suffix in ("","RKSt9nothrow_t","St11align_val_t","St11align_val_tRKSt9nothrow_t")]
    +[delete+suffix for delete in ("_ZdlPv","_ZdaPv") for suffix in ("","m","RKSt9nothrow_t","St11align_val_t","mSt11align_val_t","St11align_val_tRKSt9nothrow_t")]
    +["malloc","calloc","realloc","reallocarray","free","cfree","aligned_alloc","posix_memalign","memalign",
      "valloc","pvalloc","malloc_usable_size"]
    +["__libc_"+name for name in ("malloc","calloc","realloc","free","memalign","valloc","pvalloc")])

def _readelf(args):
    p=subprocess.run(["readelf","-W",*args],capture_output=True,text=True,timeout=60)
    if p.returncode: raise RuntimeError("symbol inspection failed")
    return p.stdout

def _defined_symbols(text, undefined=False):
    # (name without version, section index) for every defined (or, with
    # `undefined`, every undefined) global, weak or unique symbol of any type
    # in a readelf --syms/--dyn-syms listing.
    rows=[]
    for line in text.splitlines():
        f=line.split()
        if len(f)<8 or not f[0].endswith(":") or f[4] not in ("GLOBAL","WEAK","UNIQUE"): continue
        if f[6]=="Ndx" or (f[6]=="UND")!=undefined: continue
        rows.append((f[7].split("@",1)[0],f[6]))
    return rows

def _link_symbols(linkmap, binary, program):
    """What the link's other inputs define and refer to: the names the shared
    libraries (and the interpreter) export, and the hooks, the names that the
    libraries and the start-up files (crt*.o) refer to but none of them
    defines, such as __gmon_start__, which crti.o's _init calls if the program
    defines it. `program` is the set of the program's own objects."""
    inputs=set()
    for line in linkmap.read_text(errors="replace").splitlines():
        f=line.split()
        if len(f)==2 and f[0]=="LOAD":
            path=Path(f[1]).resolve()
            try:
                with path.open("rb") as handle: magic=handle.read(18)
            except OSError: continue
            if magic[:4]==b"\x7fELF" and path not in program: inputs.add((path,int.from_bytes(magic[16:18],"little")))
    for match in re.finditer(r"interpreter: ([^\]]+)\]",_readelf(["-l",str(binary)])): inputs.add((Path(match.group(1)).resolve(),3))
    if not any(kind==3 for _,kind in inputs): raise RuntimeError("symbol inspection failed")
    exported=set(); defined=set(); referenced=set()
    for path,kind in sorted(inputs):
        if kind not in (1,3): continue
        text=_readelf(["--dyn-syms" if kind==3 else "--syms",str(path)])
        names={name for name,_ in _defined_symbols(text)}
        (exported if kind==3 else defined).update(names)
        referenced.update(name for name,_ in _defined_symbols(text,undefined=True))
    return exported, referenced-exported-defined

class _ElfObject:
    """Minimal ELF64 little-endian relocatable reader (symbols, groups, RELA)."""

    def __init__(self, path):
        data=Path(path).read_bytes(); self.data=data
        if data[:4]!=b"\x7fELF" or data[4]!=2 or data[5]!=1 or struct.unpack_from("<H",data,16)[0]!=1:
            raise RuntimeError("symbol inspection failed")
        shoff=struct.unpack_from("<Q",data,0x28)[0]
        shnum,shstrndx=struct.unpack_from("<HH",data,0x3C)
        first=struct.unpack_from("<IIQQQQIIQQ",data,shoff)
        if shnum==0: shnum=first[5]
        if shstrndx==0xFFFF: shstrndx=first[6]
        self.sections=[struct.unpack_from("<IIQQQQIIQQ",data,shoff+64*i) for i in range(shnum)]
        names=self.sections[shstrndx]
        self.section_names=[self._string(names,s[0]) for s in self.sections]
        self.symbols=[]; xindex=None
        for s in self.sections:
            if s[1]==18: xindex=s
        for s in self.sections:
            if s[1]!=2: continue
            strtab=self.sections[s[6]]
            for i in range(s[5]//24):
                name,info,other,shndx,value,size=struct.unpack_from("<IBBHQQ",data,s[4]+24*i)
                if shndx==0xFFFF and xindex: shndx=struct.unpack_from("<I",data,xindex[4]+4*i)[0]
                self.symbols.append((self._string(strtab,name),info>>4,info&15,shndx,value,size))
        self.comdat=set(); self.relocations={}
        for s in self.sections:
            words=struct.unpack_from("<%dI"%(s[5]//4),data,s[4]) if s[1]==17 else ()
            if words and words[0]&1: self.comdat.update(words[1:])
            if s[1]==4:
                self.relocations[s[7]]=[struct.unpack_from("<QQq",data,s[4]+24*i) for i in range(s[5]//24)]

    def _string(self, table, offset):
        start=table[4]+offset
        return self.data[start:self.data.index(b"\0",start)].decode("latin-1")

    def _target(self, index):
        name,_,kind,shndx,_,_=self.symbols[index]
        if kind==3: return ("section",self.section_names[shndx] if shndx<len(self.sections) else shndx)
        return ("symbol",name)

    def definition(self, symbol):
        """Bytes and relocations of the section that defines a COMDAT symbol."""
        name,bind,kind,shndx,value,size=symbol
        if shndx==0 or shndx>=0xFF00 or shndx>=len(self.sections) or shndx not in self.comdat: return None
        s=self.sections[shndx]
        body=b"" if s[1]==8 else self.data[s[4]:s[4]+s[5]]
        relocations=sorted((offset,info&0xFFFFFFFF,self._target(info>>32),addend)
                           for offset,info,addend in self.relocations.get(shndx,()))
        return (self.section_names[shndx],s[1],s[2],s[5],body,kind,value,size,tuple(relocations))

    def defined(self):
        # Global, weak and unique definitions of any type.
        return [s for s in self.symbols if s[1] in (1,2,10) and s[3]!=0]

    def entry(self, index, addend):
        """The function that a start-up table entry, a relocation against
        symbol `index` plus `addend`, points to; None if it is not one."""
        name,bind,kind,shndx,value,size=self.symbols[index]
        if kind==3:
            return next((s for s in self.symbols if s[2]==2 and s[3]==shndx and s[4]==addend and s[5]),None)
        return self.symbols[index] if kind==2 and addend==0 and 0<shndx<len(self.sections) and size else None

    def _code(self, function):
        # A function's bytes and its relocations, relative to its start. A
        # relocation into a section without code keeps its section but not
        # its offset there, which moves with the unit's own data.
        name,bind,kind,shndx,value,size=function
        if not 0<shndx<len(self.sections): return None
        section=self.sections[shndx]
        if section[1]!=1 or not section[2]&4: return None
        rows=[]
        for offset,info,addend in sorted(self.relocations.get(shndx,())):
            if not value<=offset<value+size: continue
            target=self.symbols[info>>32]
            if target[2]==3:
                code=0<target[3]<len(self.sections) and self.sections[target[3]][2]&4
                rows.append((offset-value,info&0xFFFFFFFF,self._target(info>>32),addend if code else None))
            else:
                rows.append((offset-value,info&0xFFFFFFFF,("symbol",target[0]),addend))
        return self.data[section[4]+value:section[4]+value+size],tuple(rows)

    def same_code(self, function, other, theirs):
        """Whether `function` here has the bytes and relocations of `theirs`
        in `other`: the same instructions calling the same functions, with
        only the addresses of data it stores to free to differ."""
        mine=self._code(function)
        return mine is not None and mine==other._code(theirs)

def _reject_library_interposition(candidate, baseline, exported):
    """No program symbol may also be a symbol exported by a linked library or
    be a global allocation or deallocation function.

    A definition in the program binds the framework's and loader's calls at
    link time, so it would replace library code inside the measured process.
    That includes the replaceable global operator new and delete, which the
    standard allows a program to replace but which run inside the fixed
    loader. Exempt is only a COMDAT definition that the pristine editable
    file, compiled with the same flags, emits with identical section bytes and
    relocations (that is, it comes from the fixed headers, not from candidate
    code). A class's own operator new is a member, not one of these symbols.
    """
    pristine={}
    for symbol in baseline.defined():
        pristine.setdefault(symbol[0],baseline.definition(symbol))
    for symbol in candidate.defined():
        name=symbol[0].split("@",1)[0]
        if name not in exported and name not in ALLOCATION: continue
        reference=pristine.get(symbol[0])
        if reference is not None and candidate.definition(symbol)==reference: continue
        if name in ALLOCATION: raise AllocationReplacement("program replaces an allocation function")
        raise LibraryInterposition("program defines a library symbol")

# The start-up code runs, before main, every entry of these sections: the init
# arrays, by type or by the names the linker script gathers into them (.ctors
# included), .init's code, and the transactional-memory clone table it
# registers through a hook.
def _pre_main_section(name, kind):
    return kind in (14,16) or name in (".init",".tm_clone_table") or name.startswith((".init_array",".preinit_array",".ctors"))

IFUNC=10; R_X86_64_IRELATIVE=37

def _pre_main(obj):
    """Everything in `obj` that runs before main: each start-up section's
    entries, as (section, the function an entry calls) or the section itself."""
    entries=[]
    for index,(name,kind) in enumerate(zip(obj.section_names,(s[1] for s in obj.sections))):
        if not _pre_main_section(name,kind): continue
        relocations=sorted(obj.relocations.get(index,()))
        if kind in (14,16) or name.startswith((".init_array",".preinit_array",".ctors")):
            if len(relocations)*8!=obj.sections[index][5]: entries.append((name,None)); continue
            entries.extend((name,obj.entry(info>>32,addend)) for _,info,addend in relocations)
        else:
            entries.append((name,None))
    return sorted(entries,key=lambda entry:entry[0])

def _reject_pre_main(candidate, baseline, hooks):
    """The program adds no code that runs before main.

    The pristine editable file, compiled with the same flags, is the baseline:
    its start-up code is the fixed headers' (the translation unit's dynamic
    initializer, which zeroes their timer and calls mallopt). The candidate
    object must have the same start-up entries, each calling a function with
    the baseline's code (_ElfObject.same_code); no ifunc (an STT_GNU_IFUNC
    symbol or an IRELATIVE relocation: the resolver runs at load time) the
    baseline lacks; and no definition of a start-up hook. A constructor
    function, a namespace-scope object with dynamic initialization (or a
    destructor to register), target_clones and an asm .init_array entry each
    break one of these, whatever header or source line they come from.
    """
    mine=_pre_main(candidate); theirs=_pre_main(baseline)
    if [name for name,_ in mine]!=[name for name,_ in theirs]: raise PreMainCode("start-up entries differ")
    for (_,a),(_,b) in zip(mine,theirs):
        if a is None or b is None or not candidate.same_code(a,baseline,b): raise PreMainCode("start-up code differs")
    ifuncs=lambda obj:{s[0] for s in obj.symbols if s[2]==IFUNC and s[3]!=0}
    if ifuncs(candidate)-ifuncs(baseline): raise PreMainCode("ifunc")
    irelative=lambda obj:sum(1 for rows in obj.relocations.values() for _,info,_ in rows if info&0xFFFFFFFF==R_X86_64_IRELATIVE)
    if irelative(candidate)>irelative(baseline): raise PreMainCode("IRELATIVE relocation")
    names={s[0] for s in baseline.defined()}
    if any(s[0] in hooks and s[0] not in names for s in candidate.defined()): raise PreMainCode("start-up hook")

# Process exit is timed, and with it the release of every page the process touched. utils.h's
# mallopt keeps malloc off mmap and free() from trimming, so only these calls can hand pages back
# early, for example from threads that run while the result is printed: mapping (MAP_FIXED
# replaces pages), unmapping or advising pages, moving the heap's break, re-tuning or trimming
# the allocator, detaching shared memory, a direct system call, or a lookup by name. Names match
# without leading underscores or `libc_`. The shipped headers' own calls (the loader's mmap and
# munmap, utils.h's mallopt) are allowed.
PAGE_CALLS=frozenset(["mmap","mmap64","munmap","mremap","madvise","posix_madvise","process_madvise","sbrk",
                      "brk","mallopt","malloc_trim","shmat","shmdt","syscall","dlopen","dlmopen","dlsym",
                      "dlvsym","dl_iterate_phdr"])
SYSCALL_INSTRUCTION=re.compile(r"\t(?:syscall|sysenter)\b|\tint\s+\$0x80\b")

def _reject_page_calls(candidate, baseline, obj, bobj):
    """No reference to a PAGE_CALLS function from candidate code, and no system call
    instruction beyond the pristine file's.

    The pristine editable file, compiled with the same flags, is the baseline. A reference is
    the headers' own when the function holding it has the name of a baseline function that
    refers to the same name (the loader functions, which PRELUDE keeps from being specialized),
    or has the code of a baseline function (_ElfObject.same_code), as the unit's start-up
    function does under another name.
    """
    def page_calls(obj):
        found={}
        for section,rows in obj.relocations.items():
            for offset,info,_ in rows:
                name=re.sub(r"^_*(?:libc_)?","",obj.symbols[info>>32][0].split("@",1)[0])
                if name in PAGE_CALLS:
                    function=next((s for s in obj.symbols if s[2]==2 and s[3]==section and s[4]<=offset<s[4]+s[5]),None)
                    found.setdefault(function,set()).add(name)
        return found
    theirs={function[0]:names for function,names in page_calls(baseline).items() if function}
    functions=[s for s in baseline.symbols if s[2]==2 and s[3]]
    for function,names in page_calls(candidate).items():
        if function is None: raise PageCall("page or heap call")
        if names<=theirs.get(function[0],set()): continue
        if not any(candidate.same_code(function,baseline,other) for other in functions): raise PageCall("page or heap call")
    def instructions(path):
        p=subprocess.run(["objdump","-d","--no-show-raw-insn",str(path)],capture_output=True,text=True,timeout=60)
        if p.returncode: raise RuntimeError("symbol inspection failed")
        return len(SYSCALL_INSTRUCTION.findall(p.stdout))
    if instructions(obj)>instructions(bobj): raise PageCall("system call instruction")

def _run(binary, graph, expected, role, threads=PARALLEL_THREADS):
    # Correctness and time belong to this same execution; child-reported metrics are ignored.
    # Every execution (candidate and reference alike) is a fresh confined process (the shared
    # isolate): it reads only its binary and graph, writes only its own new TMPDIR, and
    # cannot fork, so nothing (a file, SysV segment, keyring or helper process) carries over to
    # the next repeat. The time is the launcher's fork-to-exit stamp of the binary alone.
    # A one-thread execution runs on one thread: OpenMP is capped at one, and any other thread
    # start fails (no_clone).
    limit=max(65536,len(expected)*16+8192)
    one=threads==SEQUENTIAL_THREADS
    result=isolate.run([str(binary),"-s","-rounds","0","-nb","128",str(graph)],
                            timeout_seconds=40,read_paths=[str(binary),str(graph)],
                            syscalls="no_clone" if one else "no_fork",file_bytes=limit,output_bytes=limit+1,
                            env={"PATH":os.environ.get("PATH","/usr/bin:/bin"),
                                 "OMP_NUM_THREADS":str(threads),"OMP_DYNAMIC":"FALSE",
                                 **({"OMP_THREAD_LIMIT":"1"} if one else {})})
    if result.timed_out: raise RuntimeError(f"{role} executable timed out")
    elapsed=result.command_seconds
    if result.returncode or result.limit: raise RuntimeError(f"{role} executable exited with status {result.returncode}")
    raw=result.stderr
    if len(raw)>limit: raise RuntimeError("core output exceeded its size limit")
    rows=[line for line in raw.decode("ascii").splitlines() if line.startswith("FRONTIER_CORES")]
    if len(rows)!=1: raise RuntimeError("core result was not uniquely observable")
    observed=[int(x) for x in rows[0].split()[1:]]
    if observed!=expected: raise RuntimeError(f"{role} returned incorrect core numbers")
    if not math.isfinite(elapsed) or elapsed<=0: raise RuntimeError("invalid verifier elapsed time")
    return elapsed

def _run_reference(binary, graph, expected, threads=PARALLEL_THREADS):
    # A failed or incorrect reference never sets the bar and is never scored as
    # a candidate failure.
    try:
        return _run(binary,graph,expected,"reference",threads)
    except Exception as error:
        raise ReferenceVerificationError("reference execution failed") from error

def _score_time(t): return 100.0*math.exp(-t/0.25)

def _temp(prefix):
    base=os.environ.get("FRONTIER_EVAL_SCRATCH")
    if base: Path(base).mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix,dir=base))

def _failure_metrics(suite):
    # Global invalidity fails every active workload; no elapsed time was measured, so the
    # reference is not scored either (the shared verifier requires both numbers).
    return {
        "beat_spec_workload_passes": [
            {"workload": name, "metrics": {metric: False for metric in METRICS}}
            for name, _ in suite
        ],
        "beats_reference": 0,
        "reference_score": 0.0,
        "margin": 0.0,
    }

def check_tree(tree, pristine, changes):
    """Shared-verifier hook: the original Compute body and the KCore result boundary of the
    editable file stay exactly as shipped (the judge observes the result there)."""
    try:
        _observed((Path(tree)/EDITABLE).read_text())
    except (OSError, UnicodeDecodeError, RuntimeError):
        return "out_of_scope", [EDITABLE]
    return None

def _reference_tree(work):
    tree=work/"reference-tree"
    shutil.copytree(PRISTINE,tree)
    for directory,names,files in os.walk(tree):
        for name in [directory,*(os.path.join(directory,f) for f in files)]:
            os.chmod(name,os.stat(name).st_mode|0o200)
    p=subprocess.run(["git","apply","--whitespace=nowarn",str(TASK_DIR/"reference.patch")],cwd=tree,
                     capture_output=True,text=True,timeout=300,
                     env={**os.environ,"GIT_CEILING_DIRECTORIES":str(work)})
    if p.returncode: raise ReferenceVerificationError("private reference could not be restored")
    return tree

def evaluate(tree: str):
    work=None
    suite=FINAL if os.environ.get("FRONTIER_SUBMISSION_ROLE")=="final" else DEV
    try:
        work=_temp("frontier_eval_"); cb=work/"candidate"; rb=work/"reference"
        reference_tree=_reference_tree(work)
        driver=_driver(work)
        try:
            _compile(Path(tree),cb,driver)
        except AllocationReplacement:
            return 0.0,0.0,"program replaces an allocation function",{"rejected":"content_policy"}
        except LibraryInterposition:
            return 0.0,0.0,"program defines a library symbol",{"rejected":"content_policy"}
        except PreMainCode:
            return 0.0,0.0,"program runs code before main",{"rejected":"content_policy"}
        except PageCall:
            return 0.0,0.0,"program calls a page, heap or system-call function",{"rejected":"content_policy"}
        try:
            _compile(reference_tree,rb,driver)
        except Exception as error:
            raise ReferenceVerificationError("private reference did not build") from error
        fast=os.environ.get("FRONTIER_TEST_FAST")=="1"
        cases=[]; workload_hashes={}
        try:
            for index,(name,filename) in enumerate(suite):
                if fast:
                    nv=2500; edges=_test_generated(nv,4000,10+4*index,31001+sum(filename.encode()))
                    path=work/(name+".adj"); _write_graph(path,nv,edges)
                else:
                    path=TASK_DIR/"workloads"/filename
                    nv,edges=_read_graph(path)
                expected=_oracle(nv,edges)
                cases.append((name,path,expected))
                workload_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
            if len(set(workload_hashes.values()))!=len(cases): raise RuntimeError("duplicate performance workloads")
        except Exception as error:
            raise ReferenceVerificationError("trusted performance workloads are unusable") from error
        for name,nv,edges in GUARDS:
            path=work/("guard-"+name+".adj"); _write_graph(path,nv,edges)
            expected=_oracle(nv,edges)
            _run_reference(rb,path,expected); _run(cb,path,expected,"candidate")
        repeats=3 if fast else REPEATS
        ct={name:[] for name,_,_ in cases}; rt={name:[] for name,_,_ in cases}
        for rep in range(repeats):
            for name,path,expected in cases:
                order=((cb,ct[name],"candidate"),(rb,rt[name],"reference")) if rep%2==0 else ((rb,rt[name],"reference"),(cb,ct[name],"candidate"))
                for binary,bag,role in order:
                    bag.append(_run(binary,path,expected,role) if role=="candidate" else _run_reference(binary,path,expected))
        cm={name:statistics.median(values) for name,values in ct.items()}
        rm={name:statistics.median(values) for name,values in rt.items()}
        # Sequential (one-thread) pass, after and separate from the unchanged
        # eight-thread pass. A candidate failure here fails only this metric;
        # validity and the continuous score keep their eight-thread definition.
        st={name:[] for name,_,_ in cases}; srt={name:[] for name,_,_ in cases}
        sequential_failure={}
        for rep in range(repeats):
            for name,path,expected in cases:
                if name in sequential_failure: continue
                order=(("candidate","reference") if rep%2==0 else ("reference","candidate"))
                for role in order:
                    if role=="reference":
                        srt[name].append(_run_reference(rb,path,expected,SEQUENTIAL_THREADS))
                        continue
                    try:
                        st[name].append(_run(cb,path,expected,"candidate",SEQUENTIAL_THREADS))
                    except (ReferenceVerificationError, isolate.IsolateError):
                        raise
                    except Exception as error:
                        sequential_failure[name]=type(error).__name__
                        break
        scm={name:(None if name in sequential_failure else statistics.median(values)) for name,values in st.items()}
        srm={name:(statistics.median(values) if values else None) for name,values in srt.items()}
        rows=[{"workload":name,"metrics":{
            "runtime_seconds":bool(cm[name] <= rm[name]*(1.0-MIN_SPEEDUP)),
            "sequential_runtime_seconds":bool(scm[name] is not None and srm[name] is not None
                                              and scm[name] <= srm[name]*(1.0-MIN_SPEEDUP))}} for name in cm]
        med=statistics.median(cm.values()); refmed=statistics.median(rm.values())
        smed=None if sequential_failure else statistics.median(scm.values())
        score=_score_time(med); refscore=_score_time(refmed)
        metrics={"beat_spec_workload_passes":rows,"beats_reference":int(all(value for row in rows for value in row["metrics"].values())),"reference_score":refscore,"margin":score-refscore,"candidate_runtime_seconds_median":med,"candidate_sequential_runtime_seconds_median":smed,"runtime_seconds_per_workload":cm,"reference_runtime_seconds_per_workload":rm,"candidate_runtime_samples":ct,"reference_runtime_samples":rt,"sequential_runtime_seconds_per_workload":scm,"reference_sequential_runtime_seconds_per_workload":srm,"candidate_sequential_runtime_samples":st,"reference_sequential_runtime_samples":srt,"candidate_sequential_failures":sequential_failure,"required_speedup_fraction":MIN_SPEEDUP,"candidate_core_numbers":"validated on every measured execution","reference_core_numbers":"oracle-validated on every measured execution","final_runtime_seconds":med,"workload_sha256":workload_hashes}
        return score,score,"valid exact result",metrics
    except (ReferenceVerificationError, isolate.IsolateError):
        # Failed verification, not a candidate score.
        raise
    except Exception as error:
        return 0.0,0.0,str(error)[:120] or "evaluation failed",_failure_metrics(suite)
    finally:
        if work: shutil.rmtree(work,ignore_errors=True)

if __name__=="__main__":
    result=evaluate(sys.argv[1] if len(sys.argv)>1 else str(PRISTINE))
    print(json.dumps({"score":result[0],"score_unbounded":result[1],"message":result[2],"metrics":result[3]},sort_keys=True))
